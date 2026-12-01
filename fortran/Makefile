# Build the modern Fortran engine for levisim:
#   - Shared library (build/lib/liblevisim_fortran.{dylib,so}) for Python ctypes bindings
#   - Unified CLI executable (build/bin/levisim-fortran)
#   - Standalone Fortran self-test suite (make test)
#
# Targets:
#   make           build shared library and CLI
#   make lib       build shared library only
#   make cli       build CLI executable only
#   make test      compile and run Fortran self-tests (with bounds checks)
#   make lint      strict warning-as-error compile check (-Wall -Wextra -Wconversion -Werror)
#   make clean     remove build/

FC       = gfortran
FFLAGS   = -O3 -fPIC -std=f2008
LINTFLAGS = -O2 -fPIC -std=f2008 -Wall -Wextra -Wconversion -Wimplicit-interface -Werror
TESTFLAGS = -O2 -g -fcheck=all -std=f2008 -Wall -Wextra -Wconversion -Wimplicit-interface

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
    SHLIB_EXT   := dylib
    SHLIB_FLAGS := -dynamiclib -install_name @rpath/liblevisim_fortran.dylib
    LDLIBS      ?= -framework Accelerate
else
    SHLIB_EXT   := so
    SHLIB_FLAGS := -shared
    LDLIBS      ?= -llapack -lblas
endif

BUILD_DIR := build
OBJ_DIR   := $(BUILD_DIR)/obj
MOD_DIR   := $(BUILD_DIR)/mod
LIB_DIR   := $(BUILD_DIR)/lib
BIN_DIR   := $(BUILD_DIR)/bin

SHLIB     := $(LIB_DIR)/liblevisim_fortran.$(SHLIB_EXT)
CLI_BIN   := $(BIN_DIR)/levisim-fortran
TEST_BIN  := $(BIN_DIR)/test_fortran_core

CORE_SRCS := \
	src/constants.f90 \
	src/rng.f90 \
	src/free_space.f90 \
	src/cavity_spectra.f90 \
	src/cavity_presets.f90

CAPI_SRC  := src/c_api.f90
CLI_SRC   := src/cli.f90
TEST_SRC  := tests/test_fortran_core.f90

CORE_OBJS := $(patsubst src/%.f90,$(OBJ_DIR)/%.o,$(CORE_SRCS))
CAPI_OBJ  := $(OBJ_DIR)/c_api.o
CLI_OBJ   := $(OBJ_DIR)/cli.o

.PHONY: all lib cli test lint clean help

all: lib cli

lib: $(SHLIB)

cli: $(CLI_BIN)

$(OBJ_DIR) $(MOD_DIR) $(LIB_DIR) $(BIN_DIR):
	@mkdir -p $@

# Explicit module dependency order
$(OBJ_DIR)/constants.o: src/constants.f90 | $(OBJ_DIR) $(MOD_DIR)
	$(FC) $(FFLAGS) -J $(MOD_DIR) -I $(MOD_DIR) -c $< -o $@

$(OBJ_DIR)/rng.o: src/rng.f90 $(OBJ_DIR)/constants.o | $(OBJ_DIR) $(MOD_DIR)
	$(FC) $(FFLAGS) -J $(MOD_DIR) -I $(MOD_DIR) -c $< -o $@

$(OBJ_DIR)/free_space.o: src/free_space.f90 $(OBJ_DIR)/constants.o $(OBJ_DIR)/rng.o | $(OBJ_DIR) $(MOD_DIR)
	$(FC) $(FFLAGS) -J $(MOD_DIR) -I $(MOD_DIR) -c $< -o $@

$(OBJ_DIR)/cavity_spectra.o: src/cavity_spectra.f90 $(OBJ_DIR)/constants.o | $(OBJ_DIR) $(MOD_DIR)
	$(FC) $(FFLAGS) -J $(MOD_DIR) -I $(MOD_DIR) -c $< -o $@

$(OBJ_DIR)/cavity_presets.o: src/cavity_presets.f90 $(OBJ_DIR)/constants.o $(OBJ_DIR)/cavity_spectra.o $(OBJ_DIR)/rng.o | $(OBJ_DIR) $(MOD_DIR)
	$(FC) $(FFLAGS) -J $(MOD_DIR) -I $(MOD_DIR) -c $< -o $@

$(CAPI_OBJ): $(CAPI_SRC) $(OBJ_DIR)/constants.o $(OBJ_DIR)/free_space.o $(OBJ_DIR)/cavity_spectra.o | $(OBJ_DIR) $(MOD_DIR)
	$(FC) $(FFLAGS) -J $(MOD_DIR) -I $(MOD_DIR) -c $< -o $@

$(CLI_OBJ): $(CLI_SRC) $(CORE_OBJS) | $(OBJ_DIR) $(MOD_DIR)
	$(FC) $(FFLAGS) -J $(MOD_DIR) -I $(MOD_DIR) -c $< -o $@

$(SHLIB): $(CORE_OBJS) $(CAPI_OBJ) | $(LIB_DIR)
	$(FC) $(SHLIB_FLAGS) -o $@ $(CORE_OBJS) $(CAPI_OBJ) $(LDFLAGS) $(LDLIBS)
	@echo "built $@"

$(CLI_BIN): $(CORE_OBJS) $(CLI_OBJ) | $(BIN_DIR)
	$(FC) $(FFLAGS) -o $@ $(CORE_OBJS) $(CLI_OBJ) $(LDFLAGS) $(LDLIBS)
	@echo "built $@"

test: | $(BIN_DIR)
	@mkdir -p $(BUILD_DIR)/test_mod
	$(FC) $(TESTFLAGS) -J $(BUILD_DIR)/test_mod -I $(BUILD_DIR)/test_mod \
		$(CORE_SRCS) $(TEST_SRC) -o $(TEST_BIN) $(LDFLAGS) $(LDLIBS)
	$(TEST_BIN)

lint:
	@mkdir -p $(BUILD_DIR)/lint
	$(FC) $(LINTFLAGS) -J $(BUILD_DIR)/lint -I $(BUILD_DIR)/lint -c \
		$(CORE_SRCS) $(CAPI_SRC) $(CLI_SRC) $(TEST_SRC)
	@rm -f *.o
	@echo "lint pass complete (0 warnings)"

clean:
	rm -rf $(BUILD_DIR) *.o *.mod

help:
	@echo "targets: all lib cli test lint clean"
