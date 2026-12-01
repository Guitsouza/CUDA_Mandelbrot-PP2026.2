#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#include "mandelbrot_common.h"
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <time.h>
#endif

static void config_defaults(Config *c) {
    memset(c, 0, sizeof(*c));
    c->width = 4096; c->height = 4096; c->max_iter = 1000;
    c->bx = 16; c->by = 16; c->repeats = 5; c->warmup = 1;
    c->min_real = -2.0; c->max_real = 1.0;
    c->min_imag = -1.5; c->max_imag = 1.5;
    c->output = "mandelbrot_cuda.ppm";
}

static int fail(const char *message) {
    fprintf(stderr, "Erro: %s\n", message);
    return -1;
}

static int parse_integer(const char *text, int minimum, int *value) {
    char *end;
    long long number;
    errno = 0;
    number = strtoll(text, &end, 10);
    if (!*text || errno || *end || number < minimum || number > INT_MAX) return 0;
    *value = (int)number;
    return 1;
}

static int parse_real(const char *text, double *value) {
    char *end;
    errno = 0;
    *value = strtod(text, &end);
    return *text && !errno && !*end && isfinite(*value);
}

static int same_path(const char *left, const char *right) {
    return left && right && strcmp(left, right) == 0;
}

static void usage(const char *binary) {
    printf("Uso: %s [opcoes]\n"
           "  --width N --height N --max-iter N\n"
           "  --center-real X --center-imag Y --span S (zoom)\n"
           "  --block-x N --block-y N --mode static|dynamic\n"
           "  --workers N (blocos persistentes; 0=4*SMs) --device N\n"
           "  --repeats N --warmup N\n"
           "  --reference matriz.bin\n"
           "  --serial-seconds S (mediana serial do mesmo input)\n"
           "  --profile --csv tempos.csv --raw matriz.bin\n"
           "  --output imagem.ppm --no-image\n"
           "Padrao: 4096x4096, 1000 iteracoes, [-2,1] x [-1.5,1.5].\n", binary);
}

int parse_args(Config *c, int argc, char **argv) {
    double cr = 0, ci = 0, span = 0;
    int got_cr = 0, got_ci = 0, got_span = 0;
    config_defaults(c);
    for (int k = 1; k < argc; ++k) {
        const char *key = argv[k], *value;
        int ok = 1;
        if (!strcmp(key, "--help")) { usage(argv[0]); return 0; }
        if (!strcmp(key, "--no-image")) { c->no_image = 1; continue; }
        if (!strcmp(key, "--profile")) { c->profile = 1; continue; }
        if (k + 1 >= argc) return fail("Falta valor em argumento");
        value = argv[++k];
        if (!strcmp(key, "--width")) ok = parse_integer(value, 2, &c->width);
        else if (!strcmp(key, "--height")) ok = parse_integer(value, 2, &c->height);
        else if (!strcmp(key, "--max-iter")) ok = parse_integer(value, 1, &c->max_iter);
        else if (!strcmp(key, "--repeats")) ok = parse_integer(value, 1, &c->repeats);
        else if (!strcmp(key, "--warmup")) ok = parse_integer(value, 0, &c->warmup);
        else if (!strcmp(key, "--center-real")) { ok = parse_real(value, &cr); got_cr = 1; }
        else if (!strcmp(key, "--center-imag")) { ok = parse_real(value, &ci); got_ci = 1; }
        else if (!strcmp(key, "--span")) { ok = parse_real(value, &span); got_span = 1; }
        else if (!strcmp(key, "--output")) { c->output = value; ok = *value != '\0'; }
        else if (!strcmp(key, "--raw")) { c->raw = value; ok = *value != '\0'; }
        else if (!strcmp(key, "--csv")) { c->csv = value; ok = *value != '\0'; }
        else if (!strcmp(key, "--reference")) { c->reference = value; ok = *value != '\0'; }
        else if (!strcmp(key, "--block-x")) ok = parse_integer(value, 1, &c->bx);
        else if (!strcmp(key, "--block-y")) ok = parse_integer(value, 1, &c->by);
        else if (!strcmp(key, "--workers")) ok = parse_integer(value, 0, &c->workers);
        else if (!strcmp(key, "--device")) ok = parse_integer(value, 0, &c->device);
        else if (!strcmp(key, "--serial-seconds"))
            ok = parse_real(value, &c->serial_seconds) && c->serial_seconds > 0;
        else if (!strcmp(key, "--mode")) {
            if (!strcmp(value, "static")) c->dynamic = 0;
            else if (!strcmp(value, "dynamic")) c->dynamic = 1;
            else ok = 0;
        } else return fail("Opcao desconhecida ou indisponivel nesta versao");
        if (!ok) { fprintf(stderr, "Erro: valor invalido para %s: %s\n", key, value); return -1; }
    }
    if (got_cr || got_ci || got_span) {
        double half_imag;
        if (!(got_cr && got_ci && got_span) || span <= 0)
            return fail("Zoom exige centro real, imaginario e span positivo");
        half_imag = span * ((double)c->height / c->width) / 2.0;
        c->min_real = cr - span / 2.0; c->max_real = cr + span / 2.0;
        c->min_imag = ci - half_imag; c->max_imag = ci + half_imag;
    }
    if (!isfinite(c->max_real - c->min_real) || !isfinite(c->max_imag - c->min_imag) ||
        !(c->min_real < c->max_real) || !(c->min_imag < c->max_imag))
        return fail("Regiao invalida ou zoom alem da precisao double");
    if ((uint64_t)c->width * (uint64_t)c->height > SIZE_MAX / sizeof(int32_t) ||
        (uint64_t)c->max_iter > SIZE_MAX / 3 || (uint64_t)c->repeats > SIZE_MAX / sizeof(double))
        return fail("Dimensoes ou parametros excedem a capacidade de enderecamento");
    if (!c->dynamic && c->workers) return fail("--workers exige --mode dynamic");
    if (same_path(c->raw, c->reference) || same_path(c->csv, c->reference) ||
        (!c->no_image && same_path(c->output, c->reference)))
        return fail("Saida nao pode sobrescrever a referencia");
    if (same_path(c->raw, c->csv) || (!c->no_image &&
        (same_path(c->output, c->raw) || same_path(c->output, c->csv))))
        return fail("Use caminhos diferentes para as saidas");
    return 1;
}

int clock_now(double *seconds) {
#ifdef _WIN32
    LARGE_INTEGER counter, frequency;
    if (!QueryPerformanceFrequency(&frequency) || !QueryPerformanceCounter(&counter)) {
        fail("Falha no relogio monotono do Windows"); return 0;
    }
    *seconds = (double)counter.QuadPart / (double)frequency.QuadPart;
#else
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) {
        perror("clock_gettime"); return 0;
    }
    *seconds = (double)now.tv_sec + (double)now.tv_nsec / 1e9;
#endif
    return 1;
}

static int compare_double(const void *a, const void *b) {
    double left = *(const double *)a, right = *(const double *)b;
    return (left > right) - (left < right);
}

int sample_median(const double *values, size_t count, double *result) {
    double *copy;
    if (!values || !count || count > SIZE_MAX / sizeof(double)) {
        fail("Mediana exige amostras validas"); return 0;
    }
    copy = malloc(count * sizeof(*copy));
    if (!copy) { fail("Falha ao alocar amostras da mediana"); return 0; }
    memcpy(copy, values, count * sizeof(double));
    qsort(copy, count, sizeof(double), compare_double);
    *result = count % 2 ? copy[count / 2] : (copy[count / 2 - 1] + copy[count / 2]) / 2.0;
    free(copy);
    return 1;
}

int write_outputs(const Config *c, const int32_t *matrix) {
    FILE *file = NULL;
    unsigned char *palette = NULL, *line = NULL;
    int ok = 0;
    if (!c->no_image) {
        const int colors[6][3] = {{11,29,58},{18,56,110},{31,111,180},{34,182,200},{240,180,41},{255,243,209}};
        palette = malloc((size_t)c->max_iter * 3);
        line = malloc((size_t)c->width * 3);
        if (!palette || !line) { fail("Falha ao alocar paleta/linha"); goto cleanup; }
        for (int j = 0; j < c->max_iter; ++j) {
            double pos = log1p((double)j) / log1p((double)c->max_iter) * 5.0;
            int i = (int)pos;
            double t;
            if (i > 4) i = 4;
            t = pos - i;
            for (int ch = 0; ch < 3; ++ch)
                palette[3 * (size_t)j + ch] = (unsigned char)(colors[i][ch] + t * (colors[i+1][ch] - colors[i][ch]));
        }
        file = fopen(c->output, "wb");
        if (!file) { perror(c->output); goto cleanup; }
        if (fprintf(file, "P6\n%d %d\n255\n", c->width, c->height) < 0) goto io_error;
        for (int row = 0; row < c->height; ++row) {
            for (int col = 0; col < c->width; ++col) {
                int32_t iteration = matrix[(size_t)row * c->width + col];
                if (iteration < 0 || iteration > c->max_iter) { fail("Contagem invalida ao colorir"); goto cleanup; }
                for (int ch = 0; ch < 3; ++ch)
                    line[3 * (size_t)col + ch] = iteration >= c->max_iter ?
                        (unsigned char)colors[0][ch] : palette[3 * (size_t)iteration + ch];
            }
            if (fwrite(line, 3, (size_t)c->width, file) != (size_t)c->width) goto io_error;
        }
        { int close_result = fclose(file); file = NULL; if (close_result) goto io_error; }
    }
    if (c->raw) {
        file = fopen(c->raw, "wb");
        if (!file) { perror(c->raw); goto cleanup; }
        for (int row = 0; row < c->height; ++row)
            if (fwrite(matrix + (size_t)row*c->width, sizeof(int32_t), (size_t)c->width, file) != (size_t)c->width)
                goto io_error;
        { int close_result = fclose(file); file = NULL; if (close_result) goto io_error; }
    }
    ok = 1;
    goto cleanup;
io_error:
    fail("Falha ao gravar/fechar arquivo de saida");
cleanup:
    if (file) fclose(file);
    free(line); free(palette);
    return ok;
}

int compare_reference(const Config *c, const int32_t *matrix) {
    FILE *raw = NULL;
    int32_t *reference_row = NULL;
    uint64_t different = 0, max_diff = 0, total = (uint64_t)c->width * c->height;
    int result = -1;
    if (!c->reference) { fail("Referencia nao informada"); goto cleanup; }
    reference_row = malloc((size_t)c->width * sizeof(*reference_row));
    if (!reference_row) { fail("Falha ao alocar linha da referencia"); goto cleanup; }
    raw = fopen(c->reference, "rb");
    if (!raw) { perror(c->reference); goto cleanup; }
    for (int row = 0; row < c->height; ++row) {
        if (fread(reference_row, sizeof(int32_t), (size_t)c->width, raw) != (size_t)c->width) {
            fail("Referencia raw com tamanho incorreto ou falha de leitura"); goto cleanup;
        }
        for (int col = 0; col < c->width; ++col) {
            size_t p = (size_t)row * c->width + col;
            int32_t expected = reference_row[col];
            int64_t delta = (int64_t)matrix[p] - expected;
            uint64_t diff = (uint64_t)(delta < 0 ? -delta : delta);
            if (expected < 0 || expected > c->max_iter) { fail("Contagem invalida na referencia"); goto cleanup; }
            if (diff) ++different;
            if (diff > max_diff) max_diff = diff;
        }
    }
    if (raw && (fgetc(raw) != EOF || ferror(raw))) { fail("Referencia raw com tamanho incorreto ou falha de leitura"); goto cleanup; }
    result = different == 0 || (different <= total/10000 && max_diff <= 1);
    printf("Corretude=%s pixels_diferentes=%" PRIu64 " percentual=%.10g diferenca_maxima=%" PRIu64 "\n",
           different == 0 ? "EXATA" : result ? "TOLERANCIA_REQUER_JUSTIFICATIVA" : "FALHOU",
           different, 100.0*(double)different/(double)total, max_diff);
cleanup:
    if (raw && fclose(raw) != 0) { fail("Falha ao fechar referencia"); result = -1; }
    free(reference_row);
    return result;
}
