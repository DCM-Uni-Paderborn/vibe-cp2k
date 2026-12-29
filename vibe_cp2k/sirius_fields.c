/* Optional in-process scientific output for CP2K with SIRIUS 7.12.
 * Use only for one PW_DFT run in a fresh job directory. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <limits.h>
#include <math.h>
#include <mpi.h>
#include <sirius_c_headers.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static void *context, *kset;
static int mesh[3];
static unsigned long frame;
static FILE *output(const char *suffix) {
  char name[96];
  if (getenv("VIBE_SIRIUS_MD"))
    snprintf(name, sizeof(name), "sirius-%08lu.%s", frame, suffix);
  else
    snprintf(name, sizeof(name), "sirius.%s", suffix);
  return fopen(name, "wbx");
}

/* SIRIUS redistributes to band group zero. Gather each full G list on its
 * first rank and request no coefficients on the other band ranks. */
static void wavefunctions(int nk, int nb, int md, int rank, bool gamma) {
  int inner, local, capacity = 0;
  sirius_get_kpoint_inner_comm(&context, &inner, NULL);
  MPI_Comm_rank(MPI_Comm_f2c(inner), &local);
  sirius_get_max_num_gkvec(&kset, &capacity, NULL);
  const int ns = md == 3 ? 2 : 1, spin = 1;
  if (capacity < 1 || capacity > INT_MAX / 3 || nb > INT_MAX / capacity)
    return;
  const size_t m = (size_t)capacity;
  int *indices = malloc(4 * m * sizeof(int)),
      *vec = indices ? indices + m : NULL;
  double *all = malloc(9 * m * sizeof(double));
  double complex *coeff =
      malloc((rank == 0 ? m * ns * nb : 1) * sizeof(*coeff));
  FILE *fp = rank == 0 ? output("pw") : NULL;
  int ok = indices && all && coeff && (rank || fp);
  MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  int32_t header[] = {7122, nk, nb, ns, gamma};
  if (fp && ok)
    fwrite(header, sizeof(header), 1, fp);
  for (int ik = 1; ok && ik <= nk; ++ik) {
    int ng = 0, error = 0;
    double point[4];
    sirius_get_kpoint_properties(&kset, &ik, point + 3, point, NULL);
    sirius_get_gkvec_arrays(&kset, &ik, &ng, indices, all, all + 3 * m,
                            all + 6 * m, all + 7 * m, &error);
    ok = !error && ng > 0 && ng <= capacity;
    for (int i = 0; ok && i < 3 * ng; ++i) {
      double g = all[i] - point[i % 3];
      ok = isfinite(g) && fabs(g) < INT_MAX && fabs(g - round(g)) < 1e-7;
      if (ok)
        vec[i] = (int)round(g);
    }
    MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (!ok)
      break;
    int count = local == 0 ? ng : 0, ld = local == 0 ? ng : 1;
    sirius_get_wave_functions(&kset, point, &spin, &count, vec, coeff, &ld, &ns,
                              &error);
    ok = !error;
    if (fp && ok) {
      int32_t num = ng;
      ok = fwrite(&num, sizeof(num), 1, fp) == 1 &&
           fwrite(vec, sizeof(int), 3 * ng, fp) == (size_t)3 * ng &&
           fwrite(coeff, sizeof(*coeff), (size_t)ng * ns * nb, fp) ==
               (size_t)ng * ns * nb;
    }
    MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  }
  if (fp)
    fclose(fp);
  free(indices);
  free(all);
  free(coeff);
}

static void write_fields(void *const *gs) {
  int nb = 0, nk = 0, md = 0, size[3] = {0}, rank;
  const int first = 1;
  bool gamma = false;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  sirius_get_parameters(&context, NULL, NULL, NULL, NULL, &nb, NULL, &md, NULL,
                        NULL, size, NULL, &gamma, NULL, NULL, NULL, NULL, NULL,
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
  FILE *f = rank == 0 ? output("fields") : NULL;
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
  if (getenv("VIBE_SIRIUS_PW"))
    wavefunctions(nk, nb, md, rank, gamma);
  free(buf);
}

/* For MD, refresh the handles on each new grid and sample every converged
 * state. The calling program owns them. Every MPI rank participates in the FFT.
 */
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
  if (getenv("VIBE_SIRIUS_MD"))
    ++frame;
  else
    context = kset = NULL;
}
REGISTER(sirius_find_ground_state);
