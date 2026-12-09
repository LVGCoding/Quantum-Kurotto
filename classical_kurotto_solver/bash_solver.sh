#!/bin/bash
#usage: simply run ./bash_solver.sh
#***NOTE:make sure your directories have the correct names input_boards and output_boards***
#***NOTE: make sure all input files have the format <board_name>_input.txt!!***
#***NOTE: with the bash script there is a reported srun error and I don't know why but it doesn't effect the ouput!!***

cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1

INPUT_DIR="input_boards"
RESULTS="batch_results.txt"
THREADS=8192
BLOCK_SIZE=256

mkdir -p output_boards || exit 1
shopt -s nullglob
boards=("$INPUT_DIR"/*.txt)

#initializes results file and adds the table headers
printf '%-30s %10s %10s %10s %20s  %s\n' \
    "Board Name" "Nodes" "Edges" "Clues" \
    "Parallel Time (s)" > "$RESULTS"

#loops through all input boards
for file in "${boards[@]}"; do

    board=$(basename "$file")

    echo "Running $board..."

    #runs the solver
    output=$(srun ./kurotto_solver "$board" \
        "$THREADS" "$BLOCK_SIZE" "0" 2>&1)

    rc=$?

    #displays solver output in terminal
    printf '%s\n' "$output"

    #extracts the board statistics
    nodes=$(awk -F ': *' \
        '/^Number of nodes:/ {print $2; exit}' <<< "$output")

    edges=$(awk -F ': *' \
        '/^Number of edges:/ {print $2; exit}' <<< "$output")

    clues=$(awk -F ': *' \
        '/^Number of clues:/ {print $2; exit}' <<< "$output")

    parallel_time=$(awk -F ': *' \
        '/^Parallel runtime \(s\):/ {print $2; exit}' <<< "$output")


    #appends results of this board to the file
    printf '%-30s %10s %10s %10s %20s  %s\n' \
        "$board" \
        "${nodes:-N/A}" \
        "${edges:-N/A}" \
        "${clues:-N/A}" \
        "${parallel_time:-N/A}" >> "$RESULTS"

done

if ((${#boards[@]} == 0)); then
    echo "No .txt files found in $INPUT_DIR" >&2
fi

echo "Batch complete. Results saved to $RESULTS"
