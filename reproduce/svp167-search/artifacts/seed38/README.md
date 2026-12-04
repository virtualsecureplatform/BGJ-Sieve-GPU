# SVP-167 seed 38 run artifacts

This directory records the dimension-167, seed-38 instance from PotLLL through
the first completed MPI BKZ tour at BSD 144. The first row of
`bkz144-mpi.basis` has exact squared norm **11,577,706** (norm approximately
**3402.60283**). The `bkz144-first-vector.txt` file contains that row.

| Stage | Slurm job | Source | Artifact |
| --- | --- | --- | --- |
| PotLLL and simulation | 8744618 | Legacy NTL challenge generator, fplll PotLLL with MPFR 256-bit precision | `input.raw`, `potlll.basis`, `potlll.gso`, `potlll.time`, `simulation.json` |
| Single-node progressive BKZ through BSD 143 | 300624 | `7320b940d6a903ce76624b3fbcdf6995a25311bd` | `tour-checkpoints/`, `bkz143.basis` |
| Completed two-node MPI BKZ tour at BSD 144 | 309778 | `1f4847f222721c7f98f8b37c70c3634b66ce83ac` | `bkz144-mpi.basis`, `job-309778-completion.txt` |

The single-node bases are the end of each tour from
[`seed38-schedule.json`](../../seed38-schedule.json). The final single-node
basis matches scheduler checkpoint 060 byte for byte. The MPI run resumed from
an imported checkpoint and published its completed tour at generation 479.
It used BSD 144, D4F 23, jump 9, pump starts 0/9/18/27, and dual hash disabled.
The completion excerpt records the MPI driver's exact lattice-equivalence
check. The archive contains the basis artifacts and verification records.
Large mutable sieve pools and full telemetry remain on cluster storage.

`basis-norms.tsv` reports exact first-row squared norms from the archived
integer bases. `determinant-checks.txt` records four modular determinant
comparisons against `input.raw` for each reduced basis. From this directory,
run `sha256sum -c SHA256SUMS` to verify the artifact files.
