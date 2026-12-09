#!/usr/bin/env bash

# Download ssshtest if it is not already available.
test -e ssshtest || curl -fLsS \
    https://raw.githubusercontent.com/ryanlayer/ssshtest/master/ssshtest \
    -o ssshtest || exit 1

# Create a temporary directory for simulation outputs.
mkdir -p runs || exit 1
OUTPUT_DIR=$(mktemp -d runs/bash_test.XXXXXX) || exit 1

source ./ssshtest

# Clean up generated files after testing.
function tear_down {
    rm -rf "$OUTPUT_DIR"
}

# Test command-line help.
run cli_help python -m gelation_sim --help
assert_exit_code 0
assert_in_stdout "Simulate coarse-grained radical polymer gelation"
assert_in_stdout "--config"
assert_in_stdout "--output"

# Test a successful simulation using small test data.
run valid_simulation python -m gelation_sim \
    --config tests/data/small_config.json \
    --output "$OUTPUT_DIR"

assert_exit_code 0
assert_in_stdout "Particles: 61"
assert_in_stdout "Bonds: 0"
assert_in_stdout "Snapshots: 3"
assert_in_stdout "Reaction events: 0"
assert_in_stdout "Validation CSVs:"

# Verify the simulation manifest.
run manifest_output cat "$OUTPUT_DIR/manifest.json"
assert_exit_code 0
assert_in_stdout '"final_step": 3'
assert_in_stdout '"particle_count": 61'

# Verify particle CSV contents.
run particles_export head -n 1 "$OUTPUT_DIR/network_particles.csv"
assert_exit_code 0
assert_in_stdout "id,species,x_nm,y_nm,z_nm"

# Verify exported files exist and are nonempty.
run bonds_export test -s "$OUTPUT_DIR/network_bonds.csv"
assert_exit_code 0

run events_export test -s "$OUTPUT_DIR/events.csv"
assert_exit_code 0

run snapshot_export test -s "$OUTPUT_DIR/snapshot_index.csv"
assert_exit_code 0

run validation_constants test -s "$OUTPUT_DIR/validation_constants.csv"
assert_exit_code 0

run validation_equations test -s "$OUTPUT_DIR/validation_equations.csv"
assert_exit_code 0

run polymer_masses test -s "$OUTPUT_DIR/polymer_masses.csv"
assert_exit_code 0

# Test invalid command-line arguments.
run invalid_argument python -m gelation_sim --invalid
assert_exit_code 2
assert_in_stderr "unrecognized arguments"
assert_no_stdout
