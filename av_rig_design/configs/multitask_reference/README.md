# Reviewed CARLA collection reference

This package supplies the fixed map and lane-review configuration needed to
initialize a new EC518 three-task dataset without an earlier dataset directory.
It contains no dataset samples, RGB images, model weights or simulator binaries.

| Partition | CARLA 0.9.15 map | Selected ego approaches |
| --- | --- | ---: |
| Training | Town03_Opt | 8 |
| Validation | Town05_Opt | 4 |
| Held-out test | Town04_Opt | 4 |

`reference_plan.json`, the three selected catalogs, the original review JSONs and
all 16 Boolean negative-lane masks are byte-for-byte copies of the preserved
`ec518_multitask_20261115` collection configuration. `reference.json` inventories
every runtime asset by package-relative path and SHA-256. The plan retains the
25,000 / 1,500 / 1,500 targets, camera bounds, independent random streams and
label definitions used by that collection.

The original reviews record scoped visual approval by the project-lead and
independent simulation-geometry assistants. They explicitly state
`human_user_review_claimed: false`. Their approval applies only to the recorded
ego poses and conservative negative regions. Original pilot authorization and
later operational collection are historical provenance; shipping these files
does not create a new visual review or certify complete lane annotation.

Some review fields cite historical sample NPZs, raw teacher RGB, review figures
or additional geometry reports through relative paths outside this package.
Those paths and hashes remain verbatim archival citations; the cited files are
not shipped here and are not runtime dependencies. The [dataset guide](../../../datasets/README.md) gives the current location of the eight TRAIN pilot evidence files. Runtime review loading uses
the per-approach `path` and `sha256` fields to verify the included masks. The
catalog digest is the collector's canonical JSON-content hash; it differs from
the raw-file SHA-256 stored in `reference.json`.

Before capture, the collector must rebuild the actual CARLA catalog, select
these approach IDs and require exact equality with the frozen catalog. This
checks the server version, canonical OpenDRIVE fingerprint, ego poses, signal
topology and static vehicle geometry. A different map asset, unavailable anchor
or changed geometry must stop collection. The reference cannot approve other
maps or newly chosen approaches automatically.

The masks only bound where negative lane labels may be admitted. Every new
sample still uses its own synchronized semantic/depth teacher, full-cell FoV
and ground-consistency checks, plus the existing lane-coverage floor. Occluded
or unobserved cells remain unknown, and visible paint supplies positives. This
package does not pin rendered masks across samples or change lane, vehicle or
signal semantics. It does not resolve CARLA capture-time or shutdown faults,
guarantee identical pixels across servers, or establish perception accuracy.
