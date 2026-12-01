// wok consumer smoke test.
//
// This is the first C entry point in the project: it proves that the wok
// submodule links through wok::wok, resolves a runtime, and produces a matmul
// result that wok_check_close accepts exactly.  It is a wiring check, not a
// kernel or a benchmark.
//
// Build and run:
//     git submodule update --init --recursive
//     cmake -S . -B build
//     cmake --build build --target wok_smoke
//     ctest --test-dir build -R wok_smoke --output-on-failure

#include "wok/wok.h"

#include <stdio.h>
#include <string.h>

static const char *backend_name(wok_backend backend) { return backend == WOK_BACKEND_CUDA ? "cuda" : "cpu"; }

static int fail(wok_status status, const char *what) {
    fprintf(stderr, "wok_smoke: %s failed: %s\n", what, wok_status_str(status));
    return 1;
}

int main(void) {
    const size_t a_shape[2] = {2, 3};
    const size_t b_shape[2] = {3, 2};
    const size_t c_shape[2] = {2, 2};
    wok_runtime runtime;
    wok_arena arena;
    wok_tensor a;
    wok_tensor b;
    wok_tensor c;
    wok_tensor expected;
    wok_diff diff;
    wok_status status;
    char report[256];
    const wok_runtime *installed;

#ifdef WOK_VERSION_STRING
    printf("wok %s\n", WOK_VERSION_STRING);
#endif

    status = wok_runtime_init(&runtime, "JEPA");
    if (status != WOK_OK) {
        return fail(status, "wok_runtime_init");
    }
    installed = wok_runtime_get();
    printf("wok_smoke: backend=%s\n", backend_name(installed->resolved));

    status = wok_arena_init(&arena, 64 * 1024, WOK_BACKEND_CPU);
    if (status != WOK_OK) {
        return fail(status, "wok_arena_init");
    }

    status = wok_tensor_create(&a, &arena, WOK_DTYPE_F32, 2, a_shape, true);
    if (status == WOK_OK) {
        status = wok_tensor_create(&b, &arena, WOK_DTYPE_F32, 2, b_shape, true);
    }
    if (status == WOK_OK) {
        status = wok_tensor_create(&c, &arena, WOK_DTYPE_F32, 2, c_shape, true);
    }
    if (status == WOK_OK) {
        status = wok_tensor_create(&expected, &arena, WOK_DTYPE_F32, 2, c_shape, true);
    }
    if (status == WOK_OK) {
        status = wok_tensor_fill(&a, 1.0);
    }
    if (status == WOK_OK) {
        status = wok_tensor_fill(&b, 2.0);
    }
    if (status == WOK_OK) {
        status = wok_matmul(&c, &a, &b);
    }
    if (status == WOK_OK) {
        status = wok_tensor_fill(&expected, 6.0);
    }
    if (status != WOK_OK) {
        wok_arena_destroy(&arena);
        return fail(status, "smoke setup");
    }

    if (!wok_check_close(&c, &expected, WOK_TOL_EXACT, &diff)) {
        (void)wok_diff_format(&diff, "matmul", report, sizeof report);
        fprintf(stderr, "wok_smoke: %s\n", report);
        wok_arena_destroy(&arena);
        return 1;
    }

    printf("wok_smoke: 2x3 * 3x2 == 6 exactly\n");
    wok_arena_destroy(&arena);
    return 0;
}
