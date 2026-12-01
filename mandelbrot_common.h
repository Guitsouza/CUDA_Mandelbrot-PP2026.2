#ifndef MANDELBROT_COMMON_H
#define MANDELBROT_COMMON_H

#include <stddef.h>
#include <stdint.h>

/* A API e C; o nvcc tambem pode inclui-la na unidade .cu. */
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int width, height, max_iter;
    int bx, by, repeats, warmup, workers, device;
    double min_real, max_real, min_imag, max_imag, serial_seconds;
    int dynamic, profile, no_image;
    const char *output, *raw, *csv, *reference;
} Config;

/* 1 = configuracao valida; 0 = ajuda exibida; -1 = erro. */
int parse_args(Config *config, int argc, char **argv);
int clock_now(double *seconds);
int sample_median(const double *values, size_t count, double *result);
int write_outputs(const Config *config, const int32_t *matrix);
/* 1 = igualdade/tolerancia; 0 = matriz incorreta; -1 = falha de leitura/alocacao. */
int compare_reference(const Config *config, const int32_t *matrix);

#ifdef __cplusplus
}
#endif
#endif
