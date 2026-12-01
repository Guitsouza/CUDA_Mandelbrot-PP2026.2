#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include "mandelbrot_common.h"

typedef struct {
    int width, height, max_iter;
    double min_real, min_imag, step_real, step_imag;
} Region;

/* --fmad=false para manter as operacoes da serial. */
__device__ int escape_time(double real, double imag, int max_iter) {
    double zr_antigo = 0.0, zi_antigo = 0.0;
    int j = 0;
    for (; j < max_iter; ++j) {
        double zr_novo = zr_antigo * zr_antigo - zi_antigo * zi_antigo + real;
        double zi_novo = 2.0 * zr_antigo * zi_antigo + imag;
        if (zr_novo * zr_novo + zi_novo * zi_novo > 4.0) break;
        zr_antigo = zr_novo;
        zi_antigo = zi_novo;
    }
    return j;
}

/* Cada thread calcula um pixel; cycles so e usado na medicao de carga. */
__device__ void compute_tile(int32_t *out, Region r, unsigned int tile, unsigned int tiles_x,
                             unsigned long long *cycles) {
    __shared__ unsigned long long start;
    int leader = threadIdx.x == 0 && threadIdx.y == 0;
    if (cycles) {
        __syncthreads();
        if (leader) start = clock64();
        __syncthreads();
    }

    size_t coluna = (size_t)(tile % tiles_x) * blockDim.x + threadIdx.x;
    size_t linha = (size_t)(tile / tiles_x) * blockDim.y + threadIdx.y;
    if (coluna < (size_t)r.width && linha < (size_t)r.height) {
        double real = r.min_real + (double)coluna * r.step_real;
        double imag = r.min_imag + (double)linha * r.step_imag;
        out[linha * r.width + coluna] = escape_time(real, imag, r.max_iter);
    }

    /* Os threads fora da imagem tambem precisam chegar a esta barreira. */
    if (cycles) {
        __syncthreads();
        if (leader) cycles[tile] = clock64() - start;
    }
}

/* Cada bloco recebe uma parte fixa da imagem. */
__global__ void mandelbrot_static(int32_t *out, Region r, unsigned int tiles_x,
                                 unsigned long long *cycles) {
    unsigned int tile = blockIdx.y*tiles_x + blockIdx.x;
    compute_tile(out, r, tile, tiles_x, cycles);
}

/* Cada bloco busca a proxima parte disponivel no contador. */
__global__ void mandelbrot_dynamic(int32_t *out, Region r, unsigned int tiles_x,
                                  unsigned int count, unsigned int *counter,
                                  unsigned long long *cycles) {
    __shared__ unsigned int next_tile;
    int leader = threadIdx.x == 0 && threadIdx.y == 0;
    for (;;) {
        if (leader) next_tile = atomicAdd(counter, 1u);
        __syncthreads();
        unsigned int tile = next_tile;
        if (tile >= count) return;
        compute_tile(out, r, tile, tiles_x, cycles);
        __syncthreads();
    }
}

static cudaError_t launch(const Config *c, int32_t *out, Region region, dim3 block, dim3 grid,
                          unsigned int tiles_x, unsigned int count, unsigned int *counter,
                          unsigned long long *cycles) {
    if (c->dynamic) {
        mandelbrot_dynamic<<<grid,block>>>(out,region,tiles_x,count,counter,cycles);
    } else {
        mandelbrot_static<<<grid,block>>>(out,region,tiles_x,cycles);
    }
    return cudaGetLastError();
}

static int cuda_report(cudaError_t status, const char *call, int line) {
    if (status == cudaSuccess) return 1;
    fprintf(stderr, "Erro CUDA: %s (linha %d): %s\n", call, line, cudaGetErrorString(status));
    return 0;
}
#define CUDA_TRY(call) do { if (!cuda_report((call), #call, __LINE__)) goto cleanup; } while (0)
#define CLOCK_TRY(value) do { if (!clock_now(&(value))) goto cleanup; } while (0)
#define CUDA_RELEASE(call) do { if (!cuda_report((call), #call, __LINE__)) result = 1; } while (0)

static int run_cuda(const Config *c) {
    struct cudaDeviceProp prop;
    Region region;
    dim3 block = {1,1,1}, grid = {1,1,1};
    int32_t *host = NULL, *device = NULL;
    unsigned int *counter = NULL, tx = 0, ty = 0, tile_count = 0;
    unsigned long long *cycles_device = NULL, *cycles_host = NULL, min_cycles = 0, max_cycles = 0;
    cudaEvent_t begin = NULL, kernel_end = NULL, copy_end = NULL;
    double *kernels = NULL, *copies = NULL, *totals = NULL;
    double start, end, io = 0, fbc = -1, median_kernel, median_copy, median_total;
    size_t bytes = (size_t)c->width*c->height*sizeof(int32_t), free_bytes = 0, total_bytes = 0;
    uint64_t count64 = 0, required = 0;
    int workers = 0, driver = 0, runtime = 0, correct = 1, result = 1;
    FILE *csv = NULL;

    CUDA_TRY(cudaSetDevice(c->device));
    CUDA_TRY(cudaGetDeviceProperties(&prop, c->device));
    CUDA_TRY(cudaDriverGetVersion(&driver));
    CUDA_TRY(cudaRuntimeGetVersion(&runtime));
    if (c->bx > prop.maxThreadsDim[0] || c->by > prop.maxThreadsDim[1] ||
        (int64_t)c->bx*c->by > prop.maxThreadsPerBlock) {
        fprintf(stderr, "Erro: dimensoes do bloco excedem os limites da GPU\n"); goto cleanup;
    }
    tx = (unsigned int)(((uint64_t)c->width+c->bx-1)/c->bx);
    ty = (unsigned int)(((uint64_t)c->height+c->by-1)/c->by);
    count64 = (uint64_t)tx*ty;
    if (count64 > UINT32_MAX-(uint64_t)prop.maxGridSize[0]) {
        fprintf(stderr, "Erro: quantidade de tiles excede o contador\n"); goto cleanup;
    }
    tile_count = (unsigned int)count64;
    workers = c->dynamic ? (c->workers ? c->workers : prop.multiProcessorCount*4) : 0;
    if (workers > prop.maxGridSize[0] || (!c->dynamic &&
        (tx > (unsigned int)prop.maxGridSize[0] || ty > (unsigned int)prop.maxGridSize[1]))) {
        fprintf(stderr, "Erro: grade excede os limites da GPU\n"); goto cleanup;
    }
    block.x = (unsigned int)c->bx; block.y = (unsigned int)c->by;
    grid.x = c->dynamic ? (unsigned int)workers : tx; grid.y = c->dynamic ? 1u : ty;
    region.width = c->width; region.height = c->height; region.max_iter = c->max_iter;
    region.min_real = c->min_real; region.min_imag = c->min_imag;
    region.step_real = (c->max_real-c->min_real)/(c->width-1.0);
    region.step_imag = (c->max_imag-c->min_imag)/(c->height-1.0);
    CUDA_TRY(cudaMemGetInfo(&free_bytes, &total_bytes));
    required = (uint64_t)bytes + (c->dynamic ? sizeof(unsigned int) : 0)
               + (c->profile ? count64*sizeof(unsigned long long) : 0);
    if (required > free_bytes) { fprintf(stderr, "Erro: memoria livre da GPU insuficiente\n"); goto cleanup; }
    printf("GPU=%s CC=%d.%d SMs=%d warp=%d Memoria_bytes=%zu\n", prop.name,prop.major,prop.minor,
           prop.multiProcessorCount,prop.warpSize,prop.totalGlobalMem);
    printf("Driver_API=%d Runtime=%d Toolkit_compilacao=%d Compilador=%d.%d Implementacao=CUDA_C\n",
           driver,runtime,CUDART_VERSION,__CUDACC_VER_MAJOR__,__CUDACC_VER_MINOR__);
    printf("Modo=%s Tamanho=%dx%d Max_iter=%d Bloco=%dx%d Grade=%ux%u Tiles=%ux%u\n",
           c->dynamic?"dynamic":"static",c->width,c->height,c->max_iter,c->bx,c->by,grid.x,grid.y,tx,ty);
    CLOCK_TRY(start);
    CUDA_TRY(cudaMalloc((void **)&device, bytes));
    CUDA_TRY(cudaMallocHost((void **)&host, bytes));
    if (c->dynamic) CUDA_TRY(cudaMalloc((void **)&counter, sizeof(unsigned int)));
    CUDA_TRY(cudaEventCreate(&begin));
    CUDA_TRY(cudaEventCreate(&kernel_end));
    CUDA_TRY(cudaEventCreate(&copy_end));
    kernels = (double *)malloc((size_t)c->repeats*sizeof(double));
    copies = (double *)malloc((size_t)c->repeats*sizeof(double));
    totals = (double *)malloc((size_t)c->repeats*sizeof(double));
    if (!kernels || !copies || !totals) { fprintf(stderr, "Erro: falha ao alocar amostras\n"); goto cleanup; }
    CLOCK_TRY(end);
    printf("Alocacao_eventos_s=%.10g\n", end-start);
    for (int i = 0; i < c->warmup; ++i) {
        if (c->dynamic) CUDA_TRY(cudaMemset(counter,0,sizeof(unsigned int)));
        CUDA_TRY(launch(c,device,region,block,grid,tx,tile_count,counter,NULL));
        CUDA_TRY(cudaMemcpyAsync(host,device,bytes,cudaMemcpyDeviceToHost));
        CUDA_TRY(cudaDeviceSynchronize());
    }
    for (int i = 0; i < c->repeats; ++i) {
        float kernel_ms = 0, copy_ms = 0;
        CUDA_TRY(cudaDeviceSynchronize());
        CLOCK_TRY(start);
        if (c->dynamic) CUDA_TRY(cudaMemset(counter,0,sizeof(unsigned int)));
        CUDA_TRY(cudaEventRecord(begin));
        CUDA_TRY(launch(c,device,region,block,grid,tx,tile_count,counter,NULL));
        CUDA_TRY(cudaEventRecord(kernel_end));
        CUDA_TRY(cudaMemcpyAsync(host,device,bytes,cudaMemcpyDeviceToHost));
        CUDA_TRY(cudaEventRecord(copy_end));
        CUDA_TRY(cudaEventSynchronize(copy_end));
        CLOCK_TRY(end);
        totals[i] = end-start;
        CUDA_TRY(cudaEventElapsedTime(&kernel_ms,begin,kernel_end));
        CUDA_TRY(cudaEventElapsedTime(&copy_ms,kernel_end,copy_end));
        kernels[i] = kernel_ms/1000.0; copies[i] = copy_ms/1000.0;
        printf("Repeticao=%d Kernel_s=%.10g H2D_s=0 D2H_s=%.10g Total_s=%.10g\n",i+1,kernels[i],copies[i],totals[i]);
    }
    if (c->profile) {
        CUDA_TRY(cudaMalloc((void **)&cycles_device,(size_t)tile_count*sizeof(unsigned long long)));
        cycles_host = (unsigned long long *)malloc((size_t)tile_count*sizeof(unsigned long long));
        if (!cycles_host) { fprintf(stderr, "Erro: falha ao alocar perfil\n"); goto cleanup; }
        if (c->dynamic) CUDA_TRY(cudaMemset(counter,0,sizeof(unsigned int)));
        CUDA_TRY(launch(c,device,region,block,grid,tx,tile_count,counter,cycles_device));
        CUDA_TRY(cudaDeviceSynchronize());
        CUDA_TRY(cudaMemcpy(cycles_host,cycles_device,(size_t)tile_count*sizeof(unsigned long long),cudaMemcpyDeviceToHost));
        min_cycles = max_cycles = cycles_host[0];
        for (unsigned int i = 1; i < tile_count; ++i) {
            if (cycles_host[i] < min_cycles) min_cycles = cycles_host[i];
            if (cycles_host[i] > max_cycles) max_cycles = cycles_host[i];
        }
        fbc = max_cycles ? (double)(max_cycles-min_cycles)/(double)max_cycles : 0;
        printf("FBC_tiles=%.10g Tmin_ciclos=%llu Tmax_ciclos=%llu (execucao instrumentada separada)\n", fbc,min_cycles,max_cycles);
    }
    if (c->reference) {
        correct = compare_reference(c,host);
        if (correct < 0) goto cleanup;
    }
    if (!sample_median(kernels,(size_t)c->repeats,&median_kernel) ||
        !sample_median(copies,(size_t)c->repeats,&median_copy) ||
        !sample_median(totals,(size_t)c->repeats,&median_total)) goto cleanup;
    printf("Mediana_kernel_s=%.10g Mediana_D2H_s=%.10g Mediana_total_s=%.10g\n", median_kernel,median_copy,median_total);
    if (c->serial_seconds > 0)
        printf("Speedup_total=%.10g Speedup_kernel=%.10g Eficiencia_por_SM=%.10g\n",
               c->serial_seconds/median_total,c->serial_seconds/median_kernel,c->serial_seconds/median_total/prop.multiProcessorCount);
    CLOCK_TRY(start);
    if (!write_outputs(c,host)) goto cleanup;
    CLOCK_TRY(end);
    io = end-start;
    printf("Escrita_s=%.10g\n",io);
    if (c->csv) {
        csv = fopen(c->csv,"w");
        if (!csv) { perror(c->csv); goto cleanup; }
        if (fprintf(csv,"width,height,max_iter,min_real,max_real,min_imag,max_imag,mode,block_x,block_y,grid_x,grid_y,workers,sms,repeat,kernel_s,h2d_s,d2h_s,total_s,write_s,fbc_tiles,min_cycles,max_cycles,serial_s,speedup_total,efficiency_sm,correctness,serial_statistic\n") < 0) goto io_error;
        for (int i = 0; i < c->repeats; ++i) {
            if (fprintf(csv,"%d,%d,%d,%.17g,%.17g,%.17g,%.17g,%s,%d,%d,%u,%u,%d,%d,%d,%.17g,0,%.17g,%.17g,%.17g,",
                        c->width,c->height,c->max_iter,c->min_real,c->max_real,c->min_imag,c->max_imag,
                        c->dynamic?"dynamic":"static",c->bx,c->by,grid.x,grid.y,workers,prop.multiProcessorCount,
                        i+1,kernels[i],copies[i],totals[i],io) < 0) goto io_error;
            if (fbc >= 0 && fprintf(csv,"%.17g",fbc) < 0) goto io_error;
            if (fprintf(csv,",%llu,%llu,",min_cycles,max_cycles) < 0) goto io_error;
            if (c->serial_seconds > 0 && fprintf(csv,"%.17g,%.17g,%.17g",c->serial_seconds,
                c->serial_seconds/totals[i],c->serial_seconds/totals[i]/prop.multiProcessorCount) < 0) goto io_error;
            if (c->serial_seconds <= 0 && fputs(",,",csv) == EOF) goto io_error;
            if (fprintf(csv,",%s,%s\n", c->reference ? (correct?"accepted":"failed") : "not_checked",
                        c->serial_seconds > 0 ? "median" : "") < 0) goto io_error;
        }
        { int close_result = fclose(csv); csv = NULL; if (close_result) goto io_error; }
    }
    result = correct ? 0 : 2;
    goto cleanup;
io_error:
    fprintf(stderr,"Erro: falha ao gravar/fechar CSV\n");
cleanup:
    if (csv) fclose(csv);
    free(cycles_host); free(totals); free(copies); free(kernels);
    if (copy_end) CUDA_RELEASE(cudaEventDestroy(copy_end));
    if (kernel_end) CUDA_RELEASE(cudaEventDestroy(kernel_end));
    if (begin) CUDA_RELEASE(cudaEventDestroy(begin));
    if (cycles_device) CUDA_RELEASE(cudaFree(cycles_device));
    if (counter) CUDA_RELEASE(cudaFree(counter));
    if (device) CUDA_RELEASE(cudaFree(device));
    if (host) CUDA_RELEASE(cudaFreeHost(host));
    return result;
}

int main(int argc, char **argv) {
    Config c;
    int parsed = parse_args(&c,argc,argv);
    if (parsed <= 0) return parsed == 0 ? 0 : 1;
    return run_cuda(&c);
}
