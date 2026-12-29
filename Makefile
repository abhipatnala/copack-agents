CC      ?= gcc
CFLAGS  := -O2 -Wall -Wextra -Werror -std=c11 -I csrc
BIN_DIR := bin

TEST_HELPERS := $(BIN_DIR)/merge_diff $(BIN_DIR)/uffd_daemon $(BIN_DIR)/pagemap_trim

.PHONY: all build test check analysis figures pdf clean

all: build

build: $(BIN_DIR)/uffd_daemon $(BIN_DIR)/merge_diff $(BIN_DIR)/pagemap_trim $(BIN_DIR)/memtouch_vsock

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

$(BIN_DIR)/uffd_daemon: csrc/uffd_daemon.c csrc/io_gate_shm.h | $(BIN_DIR)
	$(CC) $(CFLAGS) -o $@ csrc/uffd_daemon.c

$(BIN_DIR)/merge_diff: csrc/merge_diff.c csrc/io_gate_shm.h | $(BIN_DIR)
	$(CC) $(CFLAGS) -o $@ csrc/merge_diff.c

$(BIN_DIR)/pagemap_trim: csrc/pagemap_trim.c | $(BIN_DIR)
	$(CC) $(CFLAGS) -o $@ csrc/pagemap_trim.c

$(BIN_DIR)/memtouch_vsock: csrc/memtouch_vsock.c | $(BIN_DIR)
	$(CC) $(CFLAGS) -static -o $@ csrc/memtouch_vsock.c

test: $(TEST_HELPERS)
	python3 -m unittest discover -s tests -v

check: $(TEST_HELPERS)
	python3 -m compileall -q copack_agents benchmarks analysis tests
	python3 -m unittest discover -s tests -v

analysis:
	python3 -m analysis --results results --out analysis/out --config analysis/contrasts.json --experiment-ids plan/experiment-ids.csv

# figures and pdf build the earlier technical report of v0.0.1 (paper-v0.0.1/).
# The paper in paper/ has its own build: paper/build.sh, see paper/BUILD.md.
figures:
	python3 paper-v0.0.1/generate_figures.py
	python3 paper2/generate_figures.py

pdf: figures
	python3 paper-v0.0.1/build_pdf.py
	python3 paper2/build_pdf.py

clean:
	rm -rf $(BIN_DIR)
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
