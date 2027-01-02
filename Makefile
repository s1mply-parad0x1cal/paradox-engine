SHELL := /usr/bin/env bash

PARADOX_BACKEND ?=
PARADOX_ARCH ?=
PARADOX_VERIFY_VARIANT ?= register

CUDA_ROOT ?= $(if $(wildcard /opt/cuda/bin/nvcc),/opt/cuda,/usr/local/cuda)
ROCM_ROOT ?= /opt/rocm
CXX_HOST ?= $(if $(wildcard /usr/bin/g++-14),/usr/bin/g++-14,g++)
NVCC ?= $(CUDA_ROOT)/bin/nvcc
HIPCC ?= $(ROCM_ROOT)/bin/hipcc
PCRE2_LIB ?= $(if $(wildcard /usr/lib/libpcre2-8.a),/usr/lib/libpcre2-8.a,$(if $(wildcard /usr/lib/x86_64-linux-gnu/libpcre2-8.a),/usr/lib/x86_64-linux-gnu/libpcre2-8.a,-lpcre2-8))

SERVER_SOURCES := csrc/server/server.cpp $(sort $(wildcard csrc/server/http/*.cpp))

ifeq ($(MAKECMDGOALS),fuzz)
.PHONY: fuzz
fuzz:
	bash tests/fuzz/run_fuzz.sh
else ifeq ($(MAKECMDGOALS),ui)
.PHONY: ui
ui:
	@command -v cargo >/dev/null 2>&1 || (echo "cargo not found; install Rust toolchain to build optional paradox-ui" >&2; exit 1)
	cd ui && RUSTFLAGS="--remap-path-prefix=$$PWD=/paradox-ui --remap-path-prefix=$$HOME=/user --remap-path-prefix=$${CARGO_HOME:-$$HOME/.cargo}=/cargo" cargo build --release
else ifeq ($(MAKECMDGOALS),check-host)
HOST_CHECK_DIR ?= build/check-host
.PHONY: check-host
check-host:
	@set -euo pipefail; \
	mkdir -p "$(HOST_CHECK_DIR)/bin"; \
	run_quiet() { local out; out="$$( "$$@" 2>&1 )" || { printf '%s\n' "$$out" >&2; exit 1; }; }; \
	run_quiet python3 tools/ci/check_manifests.py; \
	run_quiet python3 tools/ci/check_provenance.py --self-test; \
	build_if_stale() { \
	  local out="$$1" src="$$2"; shift 2; \
	  if [ ! -x "$$out" ] || [ "$$src" -nt "$$out" ] || [ -n "$$(find csrc/common csrc/server csrc/runtime -maxdepth 2 \( -name '*.h' -o -name '*.inc' -o -name '*.cpp' \) -newer "$$out" -print -quit 2>/dev/null)" ]; then \
	    $(CXX_HOST) -std=c++20 -Wall -Wextra -Werror -O2 "$$@" -o "$$out"; \
	  fi; \
	}; \
	build_if_stale "$(HOST_CHECK_DIR)/bin/client_tag" tests/v93/client_tag.cpp -Icsrc/server -isystem csrc/common tests/v93/client_tag.cpp; \
	run_quiet "$(HOST_CHECK_DIR)/bin/client_tag"; \
	build_if_stale "$(HOST_CHECK_DIR)/bin/profile" tests/v93/profile.cpp -isystem csrc/common tests/v93/profile.cpp; \
	run_quiet "$(HOST_CHECK_DIR)/bin/profile"; \
	build_if_stale "$(HOST_CHECK_DIR)/bin/arena" tests/v93/arena.cpp -isystem csrc/common tests/v93/arena.cpp -lz; \
	run_quiet python3 -c 'import hashlib,json,os,struct,subprocess,sys,zlib; exe,stub=sys.argv[1],sys.argv[2]; fb,ab=3702685696,5169451008; hs=[(fb,641728512),(4344414208,22368256),(4366782464,22368256),(4389150720,22372352)]; sc=[(4411523072+i*67108864,67108864) for i in range(6)]+[(4814176256,100663296),(4914839552,83886080),(4998725632,83886080),(5082611712,86839296)]; doc={"pdx_format_version":2,"model_id":"Qwen3.5-9B-idp-v2-v0.5.1","chat_template_family":"qwen35","model_descriptor":{"hidden_size":4096,"hc_count":1,"num_hidden_layers":32,"mtp_num_hidden_layers":1,"context":32768,"vocab_size":248320,"num_attention_heads":16,"num_key_value_heads":4,"head_dim":256,"rotary_dim":64,"layer_types":["linear_attention"]*24+["full_attention"]*8},"slabs":[{"slab":"HYBRID_STATE","offset":fb,"bytes":708837376},{"slab":"SCRATCHPAD","offset":4411523072,"bytes":757927936}],"hybrid_state_slices":[{"offset":o,"bytes":b} for o,b in hs],"scratchpad_slices":[{"offset":o,"bytes":b} for o,b in sc],"entries":[]}; z=zlib.compress(json.dumps(doc).encode()); hdr=struct.pack("<8sIIQQ32s",b"PDXIDP1\0",2,len(z),fb,ab,hashlib.sha256(z).digest()); f=open(stub,"wb"); f.write(hdr); f.seek(4096); f.write(z); os.truncate(f.fileno(),fb); f.close(); rc=subprocess.run([exe,stub],env=dict(os.environ,PDX_SKIP_FILE_SHA256="1"),stdout=subprocess.DEVNULL).returncode; os.unlink(stub); sys.exit(rc)' "$(HOST_CHECK_DIR)/bin/arena" "$(HOST_CHECK_DIR)/qwen9b_stub.pdx"; \
	build_if_stale "$(HOST_CHECK_DIR)/bin/canonical_prefill" tests/v94/canonical_prefill.cpp tests/v94/canonical_prefill.cpp; \
	run_quiet "$(HOST_CHECK_DIR)/bin/canonical_prefill"; \
	build_if_stale "$(HOST_CHECK_DIR)/bin/qwen4_runtime_opts" tests/v94/qwen4_runtime_opts.cpp -Icsrc/server -isystem csrc/common tests/v94/qwen4_runtime_opts.cpp csrc/server/http/options.cpp $(PCRE2_LIB) -lz; \
	run_quiet "$(HOST_CHECK_DIR)/bin/qwen4_runtime_opts"; \
	build_if_stale "$(HOST_CHECK_DIR)/bin/retrieval_replay" tests/v94/retrieval_replay.cpp -Icsrc/server -isystem csrc/common tests/v94/retrieval_replay.cpp; \
	run_quiet python3 -c 'import json,subprocess,sys; p="\n".join([json.dumps({"source":"KEY A = 7\nKEY B = 9","retrieval":{"ids":["A","C"]}}),json.dumps({"source":"KEY A = 7\nKEY B = 9","retrieval":{"mode":"copy","ids":["A","B"]},"candidates":["KEY A = 7","KEY B = wrong"]})])+"\n"; r=[json.loads(x) for x in subprocess.check_output([sys.argv[1]],input=p,text=True).splitlines()]; assert r[0]["verified"]==1 and r[1]["verified"]==1 and r[1]["rejected_unverified"]==1' "$(HOST_CHECK_DIR)/bin/retrieval_replay"; \
	build_if_stale "$(HOST_CHECK_DIR)/bin/v94_host" tests/v94/host.cpp -Icsrc/server -isystem csrc/common tests/v94/host.cpp $(SERVER_SOURCES) csrc/server/embeddings.cpp -pthread $(PCRE2_LIB) -lz -ldl; \
	PDX_TEST_HOST="$(HOST_CHECK_DIR)/bin/v94_host" run_quiet python3 -m unittest -q tests/v94/test_retrieval.py tests/v94/test_server_routes.py; \
	run_quiet python3 -m unittest -q tests/v94/test_provenance.py tests/v94/test_pdxh_provenance.py tests/v94/test_telemetry_assets.py tests/v94/test_qualification_build.py; \
	for t in tests/v93/test_*.py; do \
	  if [ -f "$$t" ]; then \
	    run_quiet python3 -m unittest -q "$$t"; \
	  fi; \
	done; \
	BUILD_FUZZ_DIR="$(HOST_CHECK_DIR)/fuzz" FUZZ_RUNS=0 run_quiet bash tests/fuzz/run_fuzz.sh; \
	BUILD_IMG_FUZZ_DIR="$(HOST_CHECK_DIR)/fuzz-img" FUZZ_RUNS=0 run_quiet bash tests/fuzz/run_image_fuzz.sh; \
	BUILD_FUZZ_DIR="$(HOST_CHECK_DIR)/fuzz" FUZZ_RUNS=0 run_quiet bash tests/fuzz/run_retrieval_fuzz.sh; \
	CARGO_OFFLINE_FLAG=""; \
	if [ "$${CARGO_NET_OFFLINE:-}" = "true" ] || [ -f "$${CARGO_HOME:-$$HOME/.cargo}/config.toml" ] || cargo metadata --manifest-path ui/Cargo.toml --offline --format-version 1 >/dev/null 2>&1; then \
	  CARGO_OFFLINE_FLAG="--offline"; \
	fi; \
	CARGO_TARGET_DIR="$(HOST_CHECK_DIR)/ui-target" run_quiet cargo test --manifest-path ui/Cargo.toml --release --locked $$CARGO_OFFLINE_FLAG -q; \
	echo "check-host: PASS"
else

ifeq ($(strip $(PARADOX_BACKEND)),)
$(error PARADOX_BACKEND is required (set to cuda or hip))
endif

ifeq ($(strip $(PARADOX_ARCH)),)
$(error PARADOX_ARCH is required (explicit target arch; 'native' is forbidden))
endif

ifeq ($(PARADOX_ARCH),native)
$(error PARADOX_ARCH=native is forbidden; specify an explicit architecture target)
endif

CUDA_ARCHES := sm_61 sm_75 sm_86 sm_89 sm_120
HIP_ARCHES := gfx1030 gfx1031 gfx1100 gfx1101 gfx1201

ifeq ($(PARADOX_BACKEND),cuda)
  ifeq ($(filter $(PARADOX_ARCH),$(CUDA_ARCHES)),)
    $(error Unsupported CUDA PARADOX_ARCH='$(PARADOX_ARCH)'. Allowed: $(CUDA_ARCHES))
  endif
else ifeq ($(PARADOX_BACKEND),hip)
  ifeq ($(filter $(PARADOX_ARCH),$(HIP_ARCHES)),)
    $(error Unsupported HIP PARADOX_ARCH='$(PARADOX_ARCH)'. Allowed: $(HIP_ARCHES))
  endif
else
  $(error Unsupported PARADOX_BACKEND='$(PARADOX_BACKEND)'. Expected cuda or hip)
endif

ifeq ($(filter $(PARADOX_VERIFY_VARIANT),register lds),)
  $(error Unsupported PARADOX_VERIFY_VARIANT='$(PARADOX_VERIFY_VARIANT)'. Expected register or lds)
endif

BUILD_DIR ?= build/v0.9/$(PARADOX_BACKEND)-$(PARADOX_ARCH)
OBJ_DIR := $(BUILD_DIR)/obj
HOST_OBJ_DIR ?= $(OBJ_DIR)
LOG_DIR := $(BUILD_DIR)/logs
TARGET := $(BUILD_DIR)/paradox-run
PRIMITIVES_TARGET := $(BUILD_DIR)/paradox-primitives

PARADOX_CCACHE ?= auto
PARADOX_BATCH_LIST ?= 1 2 3 4 5 6 7 8 9
ALL_BATCHES := 1 2 3 4 5 6 7 8 9

ifeq ($(PARADOX_REPRODUCIBLE),1)
  CCACHE_PREFIX :=
  EFFECTIVE_BATCH_LIST := $(ALL_BATCHES)
else
  ifeq ($(PARADOX_CCACHE),1)
    CCACHE_PREFIX := ccache # Keep the space before the compiler executable.
  else ifeq ($(PARADOX_CCACHE),0)
    CCACHE_PREFIX :=
  else ifeq ($(PARADOX_CCACHE),auto)
    CCACHE_BIN := $(shell command -v ccache 2>/dev/null)
    CCACHE_PREFIX := $(if $(CCACHE_BIN),$(CCACHE_BIN) ,)
  else
    $(error Unsupported PARADOX_CCACHE='$(PARADOX_CCACHE)'. Expected 0, 1, or auto)
  endif
  ifeq ($(strip $(PARADOX_BATCH_LIST)),)
    $(error PARADOX_BATCH_LIST must not be empty)
  endif
  ifneq ($(filter-out $(ALL_BATCHES),$(PARADOX_BATCH_LIST)),)
    $(error Unsupported entries in PARADOX_BATCH_LIST='$(PARADOX_BATCH_LIST)'. Allowed: $(ALL_BATCHES))
  endif
  EFFECTIVE_BATCH_LIST := $(PARADOX_BATCH_LIST)
endif

VERIFY_DEFS :=
ifeq ($(PARADOX_VERIFY_VARIANT),lds)
  VERIFY_DEFS += -DPDX_VERIFY_LDS
endif

PARADOX_QUALIFY ?= 1
ifeq ($(PARADOX_REPRODUCIBLE),1)
  EFFECTIVE_QUALIFY := 1
  QUALIFY_DEFS :=
else ifeq ($(PARADOX_QUALIFY),0)
  EFFECTIVE_QUALIFY := 0
  QUALIFY_DEFS := -DPDX_NO_QUALIFY
else ifeq ($(PARADOX_QUALIFY),1)
  EFFECTIVE_QUALIFY := 1
  QUALIFY_DEFS :=
else
  $(error Unsupported PARADOX_QUALIFY='$(PARADOX_QUALIFY)'. Expected 0 or 1)
endif

RUNNER_FLAGS_STAMP := $(BUILD_DIR)/.runner-flags
RUNNER_FLAGS_SIG := backend=$(PARADOX_BACKEND) arch=$(PARADOX_ARCH) verify=$(PARADOX_VERIFY_VARIANT) repro=$(PARADOX_REPRODUCIBLE) qualify=$(EFFECTIVE_QUALIFY)
DEP_FLAGS = -MMD -MP -MF $(@:.o=.d) -MT $@

COMMON_DEFS := -DPDX_SERVER -DPARADOX_ARCH_STR=\"$(PARADOX_ARCH)\" $(QUALIFY_DEFS)

ENCODER_MATH_OBJ := $(HOST_OBJ_DIR)/encoder_math.o
# The drivers are ordinary host C++. Only runner.o implements their device
# operations, so a shared host directory is independent of the target arch.
ifeq ($(EFFECTIVE_QUALIFY),1)
  QUALIFY_OBJS := $(addprefix $(HOST_OBJ_DIR)/,qwen9b_qualify.o gemma_qualify.o muse_audit.o)
endif
EMBEDDINGS_OBJ := $(HOST_OBJ_DIR)/embeddings.o
SERVER_OBJS := $(patsubst csrc/server/%.cpp,$(HOST_OBJ_DIR)/%.o,$(SERVER_SOURCES))
ifeq ($(HOST_OBJ_DIR),$(OBJ_DIR))
  TELEMETRY_OBJ := $(OBJ_DIR)/telemetry.o
else
  TELEMETRY_OBJ := $(HOST_OBJ_DIR)/telemetry-$(PARADOX_BACKEND).o
endif
HOST_OBJS := $(QUALIFY_OBJS) $(SERVER_OBJS) $(EMBEDDINGS_OBJ) $(ENCODER_MATH_OBJ) $(TELEMETRY_OBJ)

BATCH_OBJS := $(patsubst %,$(OBJ_DIR)/batch-%.o,$(EFFECTIVE_BATCH_LIST))
OBJS := $(BATCH_OBJS) $(OBJ_DIR)/prefill.o $(OBJ_DIR)/launch.o $(OBJ_DIR)/sampling.o $(OBJ_DIR)/vision.o $(OBJ_DIR)/encoder.o $(OBJ_DIR)/gemma_mm.o $(OBJ_DIR)/runner.o $(SERVER_OBJS) $(TELEMETRY_OBJ)
OBJS += $(QUALIFY_OBJS) $(ENCODER_MATH_OBJ) $(EMBEDDINGS_OBJ)
PRIMITIVES_OBJS := $(BATCH_OBJS) $(OBJ_DIR)/prefill.o $(OBJ_DIR)/launch.o $(OBJ_DIR)/sampling.o $(TELEMETRY_OBJ) $(OBJ_DIR)/primitive_suite.o

ifeq ($(PARADOX_BACKEND),cuda)
  BACKEND_DEFS := -DPARADOX_BACKEND_CUDA
  NVCC_FLAGS = -O3 -std=c++20 -arch=$(PARADOX_ARCH) -ccbin=$(CXX_HOST) --fmad=false --ptxas-options=-v -lineinfo $(NVCC_REPRO_FLAGS) $(COMMON_DEFS) $(BACKEND_DEFS) -Icsrc/common -Icsrc/include -Icsrc/runtime -Icsrc/server
  ifeq ($(PARADOX_REPRODUCIBLE),1)
    NVCC_REPRO_FLAGS = --objdir-as-tempdir --frandom-seed=$(PARADOX_ARCH)-$(notdir $@)
    CUDA_BATCH_OUTPUT = $(OBJ_DIR)/batch-$*/$(@F)
  else
    CUDA_BATCH_OUTPUT = $@
  endif
  TELEM_INCS := -I$(CUDA_ROOT)/include
  WRAP_FLAGS := $(foreach op,Malloc Free Memcpy MemcpyAsync,-Xlinker --wrap=cuda$(op))
  LINK_LIBS ?= $(PCRE2_LIB) -lz -ldl
else
  BACKEND_DEFS := -DPDX_AMD -DPARADOX_BACKEND_HIP -D__AMDGCN_WAVEFRONT_SIZE=32
  HIPCC_FLAGS := --offload-arch=$(PARADOX_ARCH) -mno-wavefrontsize64 -O3 -std=c++20 -ffp-contract=off -fhip-fp32-correctly-rounded-divide-sqrt -fPIC $(COMMON_DEFS) $(BACKEND_DEFS) $(VERIFY_DEFS) -Icsrc/common -Icsrc/include -Icsrc/hip -Icsrc/runtime -Icsrc/server
  HIP_RELEASE_LINK_FLAGS := $(if $(filter 1,$(PARADOX_REPRODUCIBLE)),-fno-rtlib-add-rpath)
  TELEM_INCS := -DPDX_AMD -D__HIP_PLATFORM_AMD__ -I$(ROCM_ROOT)/include
  WRAP_FLAGS := $(foreach op,Malloc Free Memcpy MemcpyAsync,-Xlinker --wrap=hip$(op))
  LINK_LIBS ?= $(PCRE2_LIB) -lz -ldl
endif

MKDIR_DIRS := $(sort $(BUILD_DIR) $(OBJ_DIR) $(LOG_DIR) $(HOST_OBJ_DIR) $(HOST_OBJ_DIR)/http)

.PHONY: all primitives host-objs clean FORCE_RUNNER_FLAGS

all: $(TARGET)

primitives: $(PRIMITIVES_TARGET)

host-objs: $(HOST_OBJS)

$(MKDIR_DIRS):
	@mkdir -p $@

$(RUNNER_FLAGS_STAMP): FORCE_RUNNER_FLAGS | $(BUILD_DIR)
	@sig='$(RUNNER_FLAGS_SIG)'; \
	if [ ! -f "$@" ] || [ "$$(cat "$@")" != "$$sig" ]; then \
	  printf '%s\n' "$$sig" > "$@"; \
	fi

$(ENCODER_MATH_OBJ): csrc/runtime/encoder_math.S csrc/runtime/encoder_math.z | $(HOST_OBJ_DIR)
	$(CXX_HOST) -c $< -o $@

$(EMBEDDINGS_OBJ): csrc/server/embeddings.cpp csrc/server/server.h csrc/server/paradox_tap.h csrc/server/tokenizer.h csrc/server/unicode.inc csrc/server/http_parse.h csrc/server/telemetry.h csrc/common/json.h csrc/common/sha256.h csrc/common/image_io.h csrc/common/pdxv_image.h csrc/common/encoder_mm_layout.h | $(HOST_OBJ_DIR)
	$(CCACHE_PREFIX)$(CXX_HOST) -O3 -std=c++20 $(DEP_FLAGS) -Icsrc/server -Icsrc/common -c $< -o $@

$(OBJ_DIR)/runner.o: csrc/common/gemma_depth.h csrc/runtime/runner_host.h
ifeq ($(EFFECTIVE_QUALIFY),1)
$(OBJ_DIR)/runner.o: csrc/runtime/qualification.h csrc/runtime/qwen9b_qualify.h csrc/runtime/gemma_qualify.h csrc/runtime/muse_audit.h
$(QUALIFY_OBJS): $(HOST_OBJ_DIR)/%.o: csrc/runtime/%.cpp | $(HOST_OBJ_DIR)
	$(CCACHE_PREFIX)$(CXX_HOST) -O3 -std=c++20 -ffp-contract=off -fPIC -DPDX_SERVER $(DEP_FLAGS) -Icsrc/runtime -Icsrc/common -Icsrc/server -c $< -o $@
endif
$(OBJ_DIR)/runner.o: csrc/server/server.h csrc/runtime/canonical_prefill.h csrc/runtime/gemma_attention_r2.cuh csrc/runtime/runner_common.h csrc/runtime/v2_device_primitives.cuh
$(OBJ_DIR)/runner.o $(OBJ_DIR)/encoder.o $(OBJ_DIR)/primitive_suite.o: csrc/common/sha256.h
ifeq ($(PARADOX_BACKEND),hip)
$(OBJ_DIR)/runner.o $(OBJ_DIR)/encoder.o $(OBJ_DIR)/vision.o $(OBJ_DIR)/gemma_mm.o $(OBJ_DIR)/primitive_suite.o: csrc/common/roctx_lazy.h
endif

$(SERVER_OBJS): $(HOST_OBJ_DIR)/%.o: csrc/server/%.cpp | $(HOST_OBJ_DIR) $(HOST_OBJ_DIR)/http
	$(CCACHE_PREFIX)$(CXX_HOST) -O3 -std=c++20 $(DEP_FLAGS) -Icsrc/server -Icsrc/common -c $< -o $@

$(TELEMETRY_OBJ): csrc/server/telemetry.cpp csrc/server/telemetry.h | $(HOST_OBJ_DIR)
	$(CCACHE_PREFIX)$(CXX_HOST) -O3 -std=c++20 $(TELEM_INCS) -c $< -o $@

ifeq ($(PARADOX_BACKEND),cuda)
$(OBJ_DIR)/batch-%.o: csrc/cuda/batch_sm61.cu csrc/cuda/idp_trellis_sm61.cuh csrc/cuda/fwht_q8_sm61.cuh csrc/common/pdx_math.h csrc/common/pdx_descriptors.h | $(OBJ_DIR) $(LOG_DIR)
	$(if $(NVCC_REPRO_FLAGS),@mkdir -p $(dir $(CUDA_BATCH_OUTPUT)))
	$(CCACHE_PREFIX)$(NVCC) $(NVCC_FLAGS) -DPDX_PROJECTION_ONLY -DBATCH=$* -c $< -o $(CUDA_BATCH_OUTPUT) 2>$(LOG_DIR)/batch-$*.ptxas || (cat $(LOG_DIR)/batch-$*.ptxas >&2; exit 1)
	$(if $(NVCC_REPRO_FLAGS),@mv $(CUDA_BATCH_OUTPUT) $@)

$(OBJ_DIR)/prefill.o: csrc/cuda/prefill_sm61.cu csrc/cuda/idp_trellis_prefill_sm61.cuh csrc/cuda/idp_trellis_sm61.cuh csrc/common/pdx_math.h csrc/common/pdx_descriptors.h | $(OBJ_DIR) $(LOG_DIR)
	$(CCACHE_PREFIX)$(NVCC) $(NVCC_FLAGS) -DPDX_PROJECTION_ONLY -c $< -o $@ 2>$(LOG_DIR)/prefill.ptxas || (cat $(LOG_DIR)/prefill.ptxas >&2; exit 1)

$(OBJ_DIR)/launch.o: csrc/cuda/launch_sm61.cu csrc/cuda/idp_trellis_sm61.cuh csrc/cuda/fwht_q8_sm61.cuh csrc/common/pdx_math.h csrc/common/pdx_descriptors.h | $(OBJ_DIR) $(LOG_DIR)
	$(CCACHE_PREFIX)$(NVCC) $(NVCC_FLAGS) -c $< -o $@ 2>$(LOG_DIR)/launch.ptxas || (cat $(LOG_DIR)/launch.ptxas >&2; exit 1)

$(OBJ_DIR)/sampling.o: csrc/server/sampling.cu csrc/server/sampling.h csrc/common/pdx_math.h csrc/common/pdx_descriptors.h | $(OBJ_DIR) $(LOG_DIR)
	$(CCACHE_PREFIX)$(NVCC) $(NVCC_FLAGS) -c $< -o $@ 2>$(LOG_DIR)/sampling.ptxas || (cat $(LOG_DIR)/sampling.ptxas >&2; exit 1)

$(OBJ_DIR)/vision.o: csrc/runtime/vision.cu csrc/runtime/vision.h csrc/runtime/vision.cuh csrc/runtime/vision_trace.inc csrc/runtime/v2_device_primitives.cuh csrc/backends/backend.h csrc/backends/cuda/api.cuh csrc/common/pdx_math.h csrc/common/pdx_descriptors.h csrc/common/pdxv_image.h csrc/common/image_io.h | $(OBJ_DIR) $(LOG_DIR)
	$(CCACHE_PREFIX)$(NVCC) $(NVCC_FLAGS) $(DEP_FLAGS) -DPDX_PROJECTION_ONLY -DPDX_BACKEND_NO_OPS -c $< -o $@ 2>$(LOG_DIR)/vision.ptxas || (cat $(LOG_DIR)/vision.ptxas >&2; exit 1)

$(OBJ_DIR)/encoder.o: csrc/runtime/encoder.cu csrc/runtime/encoder.cuh csrc/runtime/encoder_kernels.cuh csrc/runtime/encoder_rope.inc csrc/runtime/encoder_math.cuh csrc/runtime/encoder_poly.inc csrc/common/encoder_mm_layout.h csrc/runtime/vision.h csrc/runtime/runner_common.h csrc/backends/backend.h csrc/backends/cuda/api.cuh csrc/common/pdx_math.h csrc/common/pdx_descriptors.h csrc/common/pdx_image.h csrc/common/profile.h csrc/common/image_io.h csrc/server/server.h csrc/server/telemetry.h | $(OBJ_DIR) $(LOG_DIR)
	$(CCACHE_PREFIX)$(NVCC) $(NVCC_FLAGS) $(DEP_FLAGS) -DPDX_PROJECTION_ONLY -DPDX_BACKEND_NO_OPS -c $< -o $@ 2>$(LOG_DIR)/encoder.ptxas || (cat $(LOG_DIR)/encoder.ptxas >&2; exit 1)

$(OBJ_DIR)/gemma_mm.o: csrc/runtime/gemma_mm.cu csrc/runtime/gemma_mm.h csrc/runtime/gemma_mm.cuh csrc/runtime/v2_device_primitives.cuh csrc/backends/backend.h csrc/backends/cuda/api.cuh csrc/common/pdx_math.h csrc/common/pdx_descriptors.h csrc/common/gemma_mm_host.h csrc/common/audio_io.h csrc/common/image_io.h | $(OBJ_DIR) $(LOG_DIR)
	$(CCACHE_PREFIX)$(NVCC) $(NVCC_FLAGS) $(DEP_FLAGS) -DPDX_PROJECTION_ONLY -DPDX_BACKEND_NO_OPS -c $< -o $@ 2>$(LOG_DIR)/gemma_mm.ptxas || (cat $(LOG_DIR)/gemma_mm.ptxas >&2; exit 1)

$(OBJ_DIR)/runner.o: csrc/runtime/runner.cu $(RUNNER_FLAGS_STAMP) csrc/backends/backend.h csrc/backends/cuda/api.cuh csrc/common/pdx_math.h csrc/common/pdx_descriptors.h csrc/common/pdx_image.h csrc/common/pdxv_image.h csrc/common/image_io.h csrc/common/profile.h csrc/common/arch_traits.h csrc/common/vram_guard.h csrc/common/json.h csrc/runtime/ops.cuh csrc/runtime/vision.h csrc/runtime/vision_trace.inc csrc/runtime/pdx_v2_kernels.cuh csrc/runtime/muse_kernels.cuh csrc/runtime/runner_v2.inc csrc/runtime/runner_muse.inc csrc/runtime/runner_gemma.inc csrc/runtime/gemma_kernels.cuh csrc/runtime/gemma_attention.cuh csrc/runtime/gemma_mm.h csrc/common/audio_io.h csrc/common/gemma_mm_host.h csrc/runtime/muse_trace.inc csrc/runtime/pdxe_host.h csrc/server/session.inc csrc/cuda/gdn_sm61.cuh csrc/cuda/fattn_gqa_sm61.cuh csrc/cuda/mtp_verify_sm61.cuh | $(OBJ_DIR) $(LOG_DIR)
	$(CCACHE_PREFIX)$(NVCC) $(NVCC_FLAGS) $(DEP_FLAGS) -DPDX_PROJECTION_ONLY -c $< -o $@ 2>$(LOG_DIR)/runner.ptxas || (cat $(LOG_DIR)/runner.ptxas >&2; exit 1)

$(TARGET): $(OBJS)
	$(NVCC) -ccbin=$(CXX_HOST) -arch=$(PARADOX_ARCH) $(OBJS) $(WRAP_FLAGS) $(LINK_LIBS) -o $@

$(OBJ_DIR)/primitive_suite.o: tests/primitives/primitive_suite.cu csrc/backends/backend.h csrc/backends/cuda/api.cuh csrc/common/pdx_math.h csrc/common/pdx_descriptors.h csrc/common/profile.h csrc/runtime/ops.cuh csrc/server/sampling.h csrc/cuda/gdn_sm61.cuh csrc/cuda/fattn_gqa_sm61.cuh csrc/cuda/mtp_verify_sm61.cuh | $(OBJ_DIR) $(LOG_DIR)
	$(CCACHE_PREFIX)$(NVCC) $(NVCC_FLAGS) -DPDX_PROJECTION_ONLY -c $< -o $@ 2>$(LOG_DIR)/primitive_suite.ptxas || (cat $(LOG_DIR)/primitive_suite.ptxas >&2; exit 1)

$(PRIMITIVES_TARGET): $(PRIMITIVES_OBJS)
	$(NVCC) -ccbin=$(CXX_HOST) -arch=$(PARADOX_ARCH) $(PRIMITIVES_OBJS) $(WRAP_FLAGS) $(LINK_LIBS) -o $@
else
$(OBJ_DIR)/batch-%.o: csrc/hip/batch_gfx1030.hip csrc/hip/idp_trellis_verify_gfx1030.hiph csrc/hip/idp_trellis_gfx1030.hiph csrc/hip/fwht_q8_gfx1030.hiph csrc/hip/wave32_gfx1030.hiph csrc/common/pdx_math.h csrc/common/pdx_descriptors.h | $(OBJ_DIR) $(LOG_DIR)
	$(CCACHE_PREFIX)$(HIPCC) $(HIPCC_FLAGS) -DPDX_PROJECTION_ONLY -DBATCH=$* -c $< -o $@ >$(LOG_DIR)/batch-$*.log 2>&1 || (cat $(LOG_DIR)/batch-$*.log >&2; exit 1)

$(OBJ_DIR)/prefill.o: csrc/hip/prefill_gfx1030.hip csrc/hip/idp_trellis_prefill_gfx1030.hiph csrc/hip/idp_trellis_gfx1030.hiph csrc/hip/wave32_gfx1030.hiph csrc/common/pdx_math.h csrc/common/pdx_descriptors.h | $(OBJ_DIR) $(LOG_DIR)
	$(CCACHE_PREFIX)$(HIPCC) $(HIPCC_FLAGS) -DPDX_PROJECTION_ONLY -c $< -o $@ >$(LOG_DIR)/prefill.log 2>&1 || (cat $(LOG_DIR)/prefill.log >&2; exit 1)

$(OBJ_DIR)/launch.o: csrc/hip/launch_gfx1030.hip csrc/hip/idp_trellis_gfx1030.hiph csrc/hip/fwht_q8_gfx1030.hiph csrc/hip/wave32_gfx1030.hiph csrc/common/pdx_math.h csrc/common/pdx_descriptors.h | $(OBJ_DIR) $(LOG_DIR)
	$(CCACHE_PREFIX)$(HIPCC) $(HIPCC_FLAGS) -c $< -o $@ >$(LOG_DIR)/launch.log 2>&1 || (cat $(LOG_DIR)/launch.log >&2; exit 1)

$(OBJ_DIR)/sampling.o: csrc/server/sampling.cu csrc/server/sampling.h csrc/common/pdx_math.h csrc/common/pdx_descriptors.h | $(OBJ_DIR) $(LOG_DIR)
	$(CCACHE_PREFIX)$(HIPCC) $(HIPCC_FLAGS) -x hip -c $< -o $@ >$(LOG_DIR)/sampling.log 2>&1 || (cat $(LOG_DIR)/sampling.log >&2; exit 1)

$(OBJ_DIR)/vision.o: csrc/runtime/vision.cu csrc/runtime/vision.h csrc/runtime/vision.cuh csrc/runtime/vision_trace.inc csrc/runtime/v2_device_primitives.cuh csrc/backends/backend.h csrc/backends/hip/api.hiph csrc/common/pdx_math.h csrc/common/pdx_descriptors.h csrc/common/pdxv_image.h csrc/common/image_io.h | $(OBJ_DIR) $(LOG_DIR)
	$(CCACHE_PREFIX)$(HIPCC) $(HIPCC_FLAGS) $(DEP_FLAGS) -DPDX_PROJECTION_ONLY -DPDX_BACKEND_NO_OPS -x hip -c $< -o $@ >$(LOG_DIR)/vision.log 2>&1 || (cat $(LOG_DIR)/vision.log >&2; exit 1)

$(OBJ_DIR)/encoder.o: csrc/runtime/encoder.cu csrc/runtime/encoder.cuh csrc/runtime/encoder_kernels.cuh csrc/runtime/encoder_rope.inc csrc/runtime/encoder_math.cuh csrc/runtime/encoder_poly.inc csrc/common/encoder_mm_layout.h csrc/runtime/vision.h csrc/runtime/runner_common.h csrc/backends/backend.h csrc/backends/hip/api.hiph csrc/common/pdx_math.h csrc/common/pdx_descriptors.h csrc/common/pdx_image.h csrc/common/profile.h csrc/common/image_io.h csrc/server/server.h csrc/server/telemetry.h | $(OBJ_DIR) $(LOG_DIR)
	$(CCACHE_PREFIX)$(HIPCC) $(HIPCC_FLAGS) $(DEP_FLAGS) -DPDX_PROJECTION_ONLY -DPDX_BACKEND_NO_OPS -x hip -c $< -o $@ >$(LOG_DIR)/encoder.log 2>&1 || (cat $(LOG_DIR)/encoder.log >&2; exit 1)

$(OBJ_DIR)/gemma_mm.o: csrc/runtime/gemma_mm.cu csrc/runtime/gemma_mm.h csrc/runtime/gemma_mm.cuh csrc/runtime/v2_device_primitives.cuh csrc/backends/backend.h csrc/backends/hip/api.hiph csrc/common/pdx_math.h csrc/common/pdx_descriptors.h csrc/common/gemma_mm_host.h csrc/common/audio_io.h csrc/common/image_io.h | $(OBJ_DIR) $(LOG_DIR)
	$(CCACHE_PREFIX)$(HIPCC) $(HIPCC_FLAGS) $(DEP_FLAGS) -DPDX_PROJECTION_ONLY -DPDX_BACKEND_NO_OPS -x hip -c $< -o $@ >$(LOG_DIR)/gemma_mm.log 2>&1 || (cat $(LOG_DIR)/gemma_mm.log >&2; exit 1)

$(OBJ_DIR)/runner.o: csrc/runtime/runner.cu $(RUNNER_FLAGS_STAMP) csrc/backends/backend.h csrc/backends/hip/api.hiph csrc/common/pdx_math.h csrc/common/pdx_descriptors.h csrc/common/pdx_image.h csrc/common/pdxv_image.h csrc/common/image_io.h csrc/common/profile.h csrc/common/arch_traits.h csrc/common/vram_guard.h csrc/common/json.h csrc/hip/ops_gfx1030.hiph csrc/hip/model_gfx1030.hiph csrc/hip/rsqrt_gfx1030.hiph csrc/hip/gdn_gfx1030.hiph csrc/hip/gdn_replay_gfx1030.hiph csrc/hip/fattn_gqa_gfx1030.hiph csrc/hip/mtp_verify_gfx1030.hiph csrc/runtime/vision.h csrc/runtime/vision_trace.inc csrc/runtime/pdx_v2_kernels.cuh csrc/runtime/muse_kernels.cuh csrc/runtime/runner_v2.inc csrc/runtime/runner_muse.inc csrc/runtime/runner_gemma.inc csrc/runtime/gemma_kernels.cuh csrc/runtime/gemma_attention.cuh csrc/runtime/gemma_mm.h csrc/common/audio_io.h csrc/common/gemma_mm_host.h csrc/runtime/muse_trace.inc csrc/runtime/pdxe_host.h csrc/server/session.inc | $(OBJ_DIR) $(LOG_DIR)
	$(CCACHE_PREFIX)$(HIPCC) $(HIPCC_FLAGS) $(DEP_FLAGS) -DPDX_PROJECTION_ONLY -x hip -c $< -o $@ >$(LOG_DIR)/runner.log 2>&1 || (cat $(LOG_DIR)/runner.log >&2; exit 1)

$(TARGET): $(OBJS)
	$(HIPCC) --offload-arch=$(PARADOX_ARCH) $(HIP_RELEASE_LINK_FLAGS) $(OBJS) $(WRAP_FLAGS) $(LINK_LIBS) -o $@

$(OBJ_DIR)/primitive_suite.o: tests/primitives/primitive_suite.cu csrc/backends/backend.h csrc/backends/hip/api.hiph csrc/common/pdx_math.h csrc/common/pdx_descriptors.h csrc/common/profile.h csrc/hip/ops_gfx1030.hiph csrc/hip/model_gfx1030.hiph csrc/hip/rsqrt_gfx1030.hiph csrc/hip/gdn_gfx1030.hiph csrc/hip/fattn_gqa_gfx1030.hiph csrc/hip/mtp_verify_gfx1030.hiph csrc/server/sampling.h | $(OBJ_DIR) $(LOG_DIR)
	$(CCACHE_PREFIX)$(HIPCC) $(HIPCC_FLAGS) -DPDX_PROJECTION_ONLY -x hip -c $< -o $@ >$(LOG_DIR)/primitive_suite.log 2>&1 || (cat $(LOG_DIR)/primitive_suite.log >&2; exit 1)

$(PRIMITIVES_TARGET): $(PRIMITIVES_OBJS)
	$(HIPCC) --offload-arch=$(PARADOX_ARCH) $(HIP_RELEASE_LINK_FLAGS) $(PRIMITIVES_OBJS) $(WRAP_FLAGS) $(LINK_LIBS) -o $@
endif

-include $(QUALIFY_OBJS:.o=.d) $(SERVER_OBJS:.o=.d) $(EMBEDDINGS_OBJ:.o=.d)
-include $(OBJ_DIR)/vision.d $(OBJ_DIR)/encoder.d $(OBJ_DIR)/gemma_mm.d $(OBJ_DIR)/runner.d

clean:
	rm -rf $(BUILD_DIR)
endif
