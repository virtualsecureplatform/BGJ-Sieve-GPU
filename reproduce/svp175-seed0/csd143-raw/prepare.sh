#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
test -f ../run5_142/sieve142.done
test ! -e .pool
cp -a --reflink=always ../run5_142/.pool .
python3 validate.py >validation.log
touch copy.done
