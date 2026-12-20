# Kits and their code versions

A kit is one archive that a benchmark host gets. It holds a copy of this tree at one commit, with no `.git` folder, and the plan files of the hosts. Each result row that a kit writes has that commit in its `commit` column. [README.md](../README.md) describes the columns.

The work between two published commits can be published as one commit. Then the commit of a kit is not in the history of this repository. The hash of a tree does not change when its history changes. Thus this table gives the tree hash of each kit's commit, and you can check a tree against it.

## The kits

| Kit | Date (UTC) | Commit in its rows | Tree hash of that commit | SHA-256 of the archive | Patch | State |
|---|---|---|---|---|---|---|
| K1 | 2026-12-19 | `b989dee4b56111a76a6c3da97ce323bbdafae9f5` | `3094edf5fd0aa7b2f92361fd26aad748d1753599` | `fa852f66aa2a9851ef54fd94cb1273ab5ae8922b1a3ee02cefd3552e22db7466` | none | built, not run |
| KS, memory tree | 2026-12-19 | `4fdfbaa4b5c3d04bb5b706eb881fa7fbeb315ad4` | `2e180fff9222e265be641ddbd81753ced277dc9d` | `9d57364810c3c06a07f9b658c7e498aeaf43bae5ed34f18745a1185cb0306768` | none | built, not run |
| KS, GPU tree | 2026-12-19 | `ac0bc98fa65faeebddd033cb3292076f3847b570` | `1124974be39ce094beda1e96677a3eb3919fa18b` | the same archive | none | built, not run |
| K2, memory and GPU tree | 2026-12-19 | `0a55f8ac279bed31c83074642bb8373b7014e775` | `dc32c896e43639ee18cc235557e648fbeeacc688` | `3a27419ec2c8df13262cd36c8b5e37aaad00478743cc57a70bc4ebf4e32bbbf0` | none | built, not run |
| K2, fleet tree | 2026-12-19 | `cfcdc8bfa8f9b003b94692c25eb63dc117071a91` | `8c4c54d7ce3339f791e681dc08eb6a66c6d42783` | the same archive | none | built, not run |
| K2, one-host tree | 2026-12-19 | `a06b05576caee73f23dfd705c3f71945d9d8d067` | `969412b994b1fd962e76dc717ed2b788076a66cb` | the same archive | none | built, not run |

"Patch: none" means that the archive holds the tree of the commit with no change. The rows of such a kit have `dirty` 0 and an empty `patch_sha`.

At this commit no kit has run, and no row in this repository has one of these commit ids.

"Built, not run" means that the archive exists and that no host ran it. The state changes when a host has run the kit.

KS is a test kit. Its one archive holds two trees: one for the memory hosts and one for the GPU hosts. A row of a memory host has the commit of the memory tree. A row of a GPU host has the commit of the GPU tree.

The one archive of K2 holds three trees. The memory hosts and the GPU hosts use the first. The hosts of the fleet harness with microVM sandboxes use the second, and the hosts of the one-host runs use the third.

## What the plan of each kit runs

The table gives the plan of a kit. It does not say which runs gave rows. The result files under `results/runs/` say that.

| Kit | Hosts (AWS EC2 instance types) | Runs of the plan |
|---|---|---|
| K1 | Five memory hosts (`c5d.metal`), one for each seed from 42 to 46 | A smoke step with the id `DRY`. Then the memory harness (`benchmarks.density_stress`) runs the four limit cells of `E06` and the nine cells of `E01`. It runs two cells of `E04`, two cells of `E03`, one cell of `E03c` and one cell of `E03d`. That is 19 runs with an experiment id on each host. |
| K1 | One GPU host (`g6.8xlarge`) | A smoke step with the id `DRY`. Then the sweep step of `scripts/run_vllm_part2.sh` for `E13`: 140 probes with one reload at a time, and 60 probes with 2 and 4 reloads at a time. |
| K1 | One host with KVM and a GPU (`g7.metal`), optional | A bring-up with the id `DRY`: `scripts/run_fc_colo_pathfinder.sh firecracker` with 2 agents, then with 8 agents. It gives no number of the paper. |
| KS | One memory host (`c5d.metal`) | Smoke lines only, each with the id `DRY`: 49 lines for the memory modes, with their host steps and probes. |
| KS | One GPU host (`g6.8xlarge`) | Smoke lines only, each with the id `DRY`: 3 calls of `scripts/run_messy_real_world_gpu.sh`. The first has a fleet of 8 agents. The other two replay one short fleet file of 48 agents, one with a stock cell and one with a plugin cell. |
| KS | One GPU host (`g7.2xlarge`) | The same 3 calls, then 2 calls with `--kv-cache-memory`. Each has the id `DRY`. |
| K2 | 21 memory hosts (`c5d.metal`), in five groups of plans, with the seeds 42 to 46 | The memory harness and its drivers, from the memory and GPU tree. |
| K2 | 30 GPU hosts (`g7.2xlarge`), in seven groups of plans, with the seeds 42 to 46 | Calls of `scripts/run_messy_real_world_gpu.sh`, from the memory and GPU tree. |
| K2 | 16 hosts (`c5d.metal`): one smoke host, then three groups of five with the seeds 42 to 46 | The fleet harness with microVM sandboxes and the stand-in for the LLM server, from the fleet tree. |
| K2 | 4 hosts with KVM and GPUs (`g7.metal`), with the seeds 42 to 45 | `scripts/run_one_host.py`, from the one-host tree. |

The plan of K2 has 71 hosts in all.

A row with the id `DRY` gives no number of the paper, and the analysis build drops it.

`plan/experiment-ids.csv` gives the name of each experiment id.

The K1 archive also holds two files of a swap probe in a folder beside the tree. They are not part of the tree hash. The KS archive also holds its plan files and one fleet file beside its trees. They are not part of a tree hash.

## How to check a tree against this table

**The tree of a commit that you have.** This command prints the tree hash of a commit:

```bash
git rev-parse "HEAD^{tree}"
```

Put a commit id in the place of `HEAD` for another commit. If the hash is equal to a tree hash of the table, that commit holds the same files as the kit's commit.

**The tree of a kit whose commit is not in the history.** You cannot get that tree from this repository. You need the archive of the kit. The archives are not in this repository. Without the archive, the table is the authors' record and you cannot check it.

1. Check the archive against its SHA-256 in the table:

   ```bash
   sha256sum <archive>
   ```

2. Unpack it into a new folder:

   ```bash
   tar -xzf <archive> -C <new folder>
   ```

3. The tree is the folder `repo/` of the archive. An archive with more than one tree has one folder for each, and you do this step in each one. The folders of KS are `repo-mem/` and `repo-gpu/`. A folder of K2 is `repo-` and the first 12 hex digits of its commit. Go into `<new folder>/repo` and run:

   ```bash
   git init -q . && git add -A -f . && git write-tree
   ```

   The command prints the hash of the tree in that folder. It must be equal to the tree hash of the table. `-f` adds the files that a `.gitignore` of the tree names.

4. To list the files that differ between the kit's tree and a clone of this repository:

   ```bash
   diff -rq --exclude=.git --exclude=bin --exclude=__pycache__ <new folder>/repo <clone>
   ```

   The three `--exclude` options leave out the git folders and the build output.

Step 3 gave the tree hash of the table for K1, for the two trees of KS and for the three trees of K2. Each archive had the SHA-256 of the table.
