#!/bin/bash
# Two folders work through one list:  drive.sh <folder> <list of ids> <claims folder> <check>...
# Each line of the list is taken once, by whoever comes first.
folder=$1 list=$2 claims=$3; shift 3
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$claims"
while read -r id; do
  mkdir "$claims/$id" 2>/dev/null || continue
  python3 "$here/run.py" cell "$folder" "$id" "$@"
done <"$list"
