/* Optional in-process scientific output for CP2K with SIRIUS 7.12.
 * Use only for a single PW_DFT calculation in a fresh job directory. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <mpi.h>
#include <sirius_c_headers.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static void *context, *kset;
static int mesh[3];

static void write_fields(void *const *gs) {
  int nb = 0, nk = 0, md = 0, size[3] = {0}, rank;
  const int first = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  sirius_get_parameters(&context, NULL, NULL, NULL, NULL, &nb, NULL, &md, NULL,
                        NULL, size, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
                        NULL, NULL, NULL, NULL, NULL, NULL);
  sirius_get_num_kpoints(&kset, &nk, NULL);
  if ((md != 0 && md != 3) || nk <= 0 || nb <= 0 || (int64_t)nk * nb > 64000000)
    return;
  size_t n = 1;
  for (int a = 0; a < 3; a++) {
    if (size[a] <= 0 || n > 64000000u / size[a])
      return;
    n *= size[a];
  }
  double *buf = malloc((n > (size_t)nb ? n : (size_t)nb) * sizeof(double));
  int ready = buf != NULL, all_ready = 0;
  MPI_Allreduce(&ready, &all_ready, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (!all_ready) {
    free(buf);
    return;
  }
  FILE *f = rank == 0 ? fopen("sirius.fields", "wbx") : NULL;
  int32_t header[] = {712,     nb,      nk,      md,      mesh[0],
                      mesh[1], mesh[2], size[0], size[1], size[2]};
  if (f)
    fwrite(header, sizeof(header), 1, f);
  for (int ik = 1; ik <= nk; ++ik) {
    double point[4];
    sirius_get_kpoint_properties(&kset, &ik, point + 3, point, NULL);
    if (f)
      fwrite(point, sizeof(double), 4, f);
    sirius_get_band_energies(&kset, &ik, &first, buf, NULL);
    if (f)
      fwrite(buf, sizeof(double), nb, f);
    sirius_get_band_occupancies(&kset, &ik, &first, buf, NULL);
    if (f)
      fwrite(buf, sizeof(double), nb, f);
  }
  const char *names[] = {"rho", "magx", "magy", "magz"};
  int origin[3] = {1, 1, 1}, self = MPI_Comm_c2f(MPI_COMM_SELF);
  const bool fft = true;
  for (int a = 0; a <= md; ++a) {
    sirius_get_rg_values(gs, names[a], size, origin, size, &self, buf, &fft,
                         NULL);
    if (f)
      fwrite(buf, sizeof(double), n, f);
  }
  if (f)
    fclose(f);
  free(buf);
}

/* Retain the handles only until the converged ground-state callback returns.
 * The calling program owns them. Every MPI rank participates in the FFT. */
#ifdef __APPLE__
#define PROFILE(name) static void profile_##name
#define CALL(name) name
#define REGISTER(name)                                                         \
  __attribute__((used, section("__DATA,__interpose"))) static const struct {   \
    const void *output, *api;                                                  \
  } trace_##name = {profile_##name, name}
#else
#define PROFILE(name) void name
#define CALL(name) ((__typeof__(&name))dlsym(RTLD_NEXT, #name))
#define REGISTER(name)
#endif

PROFILE(sirius_create_kset_from_grid)(void *const *ctx, const int *grid,
                                      const int *shift, const bool *sym,
                                      void **result, int *error) {
  CALL(sirius_create_kset_from_grid)(ctx, grid, shift, sym, result, error);
  if (!error || !*error) {
    context = *ctx;
    kset = *result;
    for (int i = 0; i < 3; i++)
      mesh[i] = grid[i];
  }
}
REGISTER(sirius_create_kset_from_grid);

PROFILE(sirius_find_ground_state)(void *const *gs, const double *dt,
                                  const double *et, const double *it,
                                  const bool *guess, const int *n,
                                  const bool *save, bool *ok, int *steps,
                                  double *min, int *error) {
  CALL(sirius_find_ground_state)(gs, dt, et, it, guess, n, save, ok, steps, min,
                                 error);
  if (context && kset && ok && *ok && (!error || !*error))
    write_fields(gs);
  context = kset = NULL;
}
REGISTER(sirius_find_ground_state);
