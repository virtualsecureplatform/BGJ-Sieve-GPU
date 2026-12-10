CUBIN = $(filter-out hd_sieve_mpi,$(patsubst bin_%.cu,%, $(wildcard *.cu)))
CXX = g++
CFLAGS = -O3 -g -fopenmp -march=native -pthread -rdynamic -Wno-unused-result -Wno-format-truncation
LIBS = -L../src -lllib $(EXTRA_LDFLAGS) -lntl -lgmp -lm
INC_DIR =

CUARCH ?= -gencode arch=compute_90,code=sm_90
SURP = -diag-suppress 549,550,815,1650 -Wno-deprecated-gpu-targets $(CUARCH) -static-global-template-stub=false

NVCC ?= nvcc

all: $(CUBIN)

MPI_CPPFLAGS ?= $(shell mpicxx --showme:compile)
MPI_LIBDIR ?= $(shell mpicxx --showme:link | tr ' ' '\n' | sed -n 's/^-L//p' | head -1)
MPI_LDFLAGS ?= -L$(MPI_LIBDIR) -lmpi -Xlinker -rpath -Xlinker $(MPI_LIBDIR)

hd_sieve_mpi: bin_hd_sieve_mpi.cu mpi_bkz_driver.inc mpi_restore_fused.inc mpi_redistribute_bounded.inc mpi_sieve_runtime.cpp mpi_sieve_pipeline.inc ../src/libllib.a
	$(NVCC) -ccbin $(CXX) -Xcompiler "$(CFLAGS)" -O3 \
		bin_hd_sieve_mpi.cu mpi_sieve_runtime.cpp $(INC_DIR) $(CPPFLAGS) $(MPI_CPPFLAGS) \
		$(LIBS) $(MPI_LDFLAGS) $(SURP) -lcudart -lnuma -o $@

hd_phase_bench: bin_hd_phase_bench.cu bin_hd_sieve.cu ../src/libllib.a
	$(NVCC) -ccbin $(CXX) -Xcompiler "$(CFLAGS)" -O3 bin_hd_phase_bench.cu $(CPPFLAGS) $(LIBS) $(SURP) -lcudart -lnuma -o $@

hd_phase_bench_mpi: bin_hd_phase_bench.cu bin_hd_sieve.cu mpi_sieve_runtime.cpp mpi_sieve_pipeline.inc ../src/libllib.a
	$(NVCC) -ccbin $(CXX) -Xcompiler "$(CFLAGS)" -O3 -DHD_PHASE_BENCH_MPI=1 \
		bin_hd_phase_bench.cu mpi_sieve_runtime.cpp $(CPPFLAGS) $(MPI_CPPFLAGS) $(LIBS) $(MPI_LDFLAGS) $(SURP) -lcudart -lnuma -o $@

# Instrument the real host checker implementation, not the CUDA kernels.
# The arena-start wrapper avoids allocating a production 150+ GiB GPU cache
# for a descriptor/UID-only test; calloc wrapping injects allocation failures.
ut_checker_resize_test: ../tests/test_ut_checker_resize.cpp ../src/pool_hd.cpp ../include/pool_hd.h ../src/libllib.a
	$(CXX) $(CFLAGS) $(CPPFLAGS) -O1 -fsanitize=address,undefined -fno-omit-frame-pointer \
		-c ../src/pool_hd.cpp -o ut_checker_resize_pool.o
	$(CXX) $(CFLAGS) $(CPPFLAGS) -O1 -fsanitize=address,undefined -fno-omit-frame-pointer \
		-c ../tests/test_ut_checker_resize.cpp -o ut_checker_resize_test.o
	$(NVCC) -ccbin $(CXX) -Xcompiler "$(CFLAGS) -fsanitize=address -fsanitize=undefined -fno-omit-frame-pointer" \
		ut_checker_resize_test.o ut_checker_resize_pool.o $(LIBS) $(SURP) -lcudart -lnuma \
		-Xlinker --wrap=calloc -Xlinker --wrap=_Z19_start_ck_allocatorv -o $@

.PHONY: clean

clean:
	-rm -f $(CUBIN)

%: bin_%.cu ../src/libllib.a
	$(NVCC) -ccbin $(CXX) -Xcompiler "$(CFLAGS)" -O3 $< $(INC_DIR) $(CPPFLAGS) $(LIBS) $(SURP) -lcudart -lnuma -o $*
