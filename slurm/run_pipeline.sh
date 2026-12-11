#!/bin/bash
# Runs one pipeline STAGE (several commands in a row, on the same GPU, no re-queueing).
#   bash slurm/run_pipeline.sh <stage>
# Stages (report method in brackets; checkpoint and result names keep the old numbering):
#   train_comod [1] | train_mirror_04a [1a] | train_mirror_04b [1b] | train_mirror_04c_tol [1c] | eval_gan
#   ablate_mirror [1a check] | train_uvit [2, 2a] | eval_uvit | final_eval | timing_study [2a]
# Override settings with environment variables, e.g.  N=100 K=3 RESAMPLES=10 bash slurm/run_pipeline.sh eval_uvit
set -e
STAGE="${1:?usage: bash slurm/run_pipeline.sh <stage>}"
SIZE="${SIZE:-128}"
N="${N:-48}"; K="${K:-3}"; RESAMPLES="${RESAMPLES:-5}"; MAX_STEPS="${MAX_STEPS:-300000}"
# Methods 1, 1a, 1b and 1c must get the SAME number of training steps for a fair comparison: method 1 stopped at this step
# (18 h budget). The mirror models train more slowly per hour, so they are brought up to this step afterwards.
TARGET_STEPS="${TARGET_STEPS:-128339}"

# ---- locks: let two jobs share the GAN work without ever training the same model at the same time ----
# A GAN training stage takes a lock (checkpoints/.lock_<model>.d, owner = job id). If another job holds it, we wait; when
# that job has finished, our stage resumes the finished checkpoint, sees the budget is used up, and ends at once.
# Stale locks (owner job no longer in the queue) are removed. eval_gan waits until NO training is running.
POLL="${LOCK_POLL:-120}"
lock_alive() {   # 0 = the lock is held by a job that still exists (or we cannot tell); 1 = clearly stale
  local owner out rc; owner="$(cat "$1/owner" 2>/dev/null)"
  [ -z "$owner" ] && return 0                              # owner file not written yet: lock is just being taken
  [ "$owner" = "local" ] && return 0
  command -v squeue >/dev/null 2>&1 || return 0            # cannot ask Slurm: assume alive (never steal a lock by mistake)
  out="$(squeue -j "$owner" -h 2>&1)"; rc=$?
  echo "$out" | grep -qi "invalid job id" && return 1      # Slurm says the job does not exist any more
  [ $rc -eq 0 ] && [ -z "$out" ] && return 1               # job is not in the queue any more
  return 0                                                 # running/pending, or any other error: assume alive
}
acquire_lock() {  # acquire_lock <model name>
  LOCKDIR="checkpoints/.lock_$1.d"; mkdir -p checkpoints
  until mkdir "$LOCKDIR" 2>/dev/null; do
    if ! lock_alive "$LOCKDIR"; then echo "[lock] removing stale lock of $1"; rm -rf "$LOCKDIR"; continue; fi
    echo "[lock] $1 is being trained by job $(cat "$LOCKDIR/owner" 2>/dev/null); waiting"; sleep "$POLL"
  done
  echo "${SLURM_JOB_ID:-local}" > "$LOCKDIR/owner"
  trap 'rm -rf "$LOCKDIR"' EXIT INT TERM
  echo "[lock] took the lock for $1"
}
wait_all_locks() {
  while ls -d checkpoints/.lock_*.d >/dev/null 2>&1; do
    for d in checkpoints/.lock_*.d; do lock_alive "$d" || { echo "[lock] removing stale $d"; rm -rf "$d"; }; done
    if ls -d checkpoints/.lock_*.d >/dev/null 2>&1; then echo "[lock] other trainings still running; waiting"; sleep "$POLL"; fi
  done
}

case "$STAGE" in
  train_comod)      # Method 1: StyleGAN baseline
    acquire_lock comod
    python scripts/m3_stylegan_noninversion.py train --image-size "$SIZE" --max-hours "${HOURS:-22}" --ckpt checkpoints/comod_128.pt ;;
  train_mirror_04a) # Method 1a (mirror input only): stops at the hour budget OR at TARGET_STEPS, whichever comes first
    acquire_lock mirror_04a
    python scripts/m4_mirror_conditioned.py train --image-size "$SIZE" --max-hours "${HOURS:-22}" --max-steps "$TARGET_STEPS" --ckpt checkpoints/mirror_04a_128.pt ;;
  train_mirror_04b) # Method 1b (mirror input + strict symmetry loss).
    # (1) first bring 1a up to TARGET_STEPS (it stopped on its hour budget with fewer steps than method 1); resumes the checkpoint
    acquire_lock mirror_04a
    python scripts/m4_mirror_conditioned.py train --image-size "$SIZE" --max-hours 200 --max-steps "$TARGET_STEPS" --ckpt checkpoints/mirror_04a_128.pt
    rm -rf "$LOCKDIR"; trap - EXIT INT TERM
    # (2) then 1b itself, also up to TARGET_STEPS
    acquire_lock mirror_04b
    python scripts/m4_mirror_conditioned.py train --symmetry "${SYM:-0.1}" --image-size "$SIZE" --max-hours 200 --max-steps "$TARGET_STEPS" --ckpt checkpoints/mirror_04b_128.pt ;;
  eval_gan)         # Methods 1, 1a, 1b on N faces of each hole type (pictures; 1c does this in its own stage)
    wait_all_locks
    for mask in one_sided centre square; do
      echo "=== stylegan_noninversion / $mask ==="
      python scripts/m3_stylegan_noninversion.py eval --ckpt checkpoints/comod_128.pt --mask "$mask" --n "${N_GAN:-$N}" --K 3 --image-size "$SIZE" --save-dir "outputs/samples/stylegan_noninversion_${mask}"
      for v in 04a 04b; do
        echo "=== mirror_$v / $mask ==="
        python scripts/m4_mirror_conditioned.py eval --ckpt "checkpoints/mirror_${v}_128.pt" --name "mirror_$v" --mask "$mask" --n "${N_GAN:-$N}" --K 3 --image-size "$SIZE" --save-dir "outputs/samples/mirror_${v}_${mask}"
      done
    done ;;
  train_uvit)       # Methods 2 / 2a: the U-ViT diffusion model (trained from scratch)
    python scripts/m5_repaint.py train --amp --image-size "$SIZE" --batch-size 16 \
      --max-steps "${MAX_STEPS:-300000}" --save-every 1000 --ckpt "${UVIT_CKPT:-checkpoints/uvit_128.pt}" ;;
  eval_uvit)        # Methods 2 and 2a (last 20%, lambda 0.02) on N faces of each hole type (pictures)
    for mask in one_sided centre square; do
      U="${UVIT_CKPT:-checkpoints/uvit_128.pt}"
      python scripts/m5_repaint.py eval --ckpt "$U" --name repaint_uvit --mask "$mask" --n "$N" --K "$K" --image-size "$SIZE" --resamples "$RESAMPLES" --save-dir "outputs/samples/repaint_uvit_${mask}"
      python scripts/m6_mirror_guided_repaint.py eval --ckpt "$U" --lam 0.02 --guide-frac 0.2 --name mirror_guided_repaint_uvit --mask "$mask" --n "$N" --K "$K" --image-size "$SIZE" --resamples "$RESAMPLES" --save-dir "outputs/samples/mirror_guided_repaint_uvit_${mask}"
    done ;;
  final_eval)       # FINAL numbers for the report: fast methods on all test faces, slow methods on N_SLOW evenly spread faces.
    # Results go to outputs/results_final (with per-face values for scripts/compare_paired.py). A finished result is
    # skipped, so the job can simply be submitted again if it hits its time limit.
    export RESULTS_DIR=outputs/results_final
    NF="${N_FAST:-1500}"; NS="${N_SLOW:-300}"; U="${UVIT_CKPT:-checkpoints/uvit_128.pt}"; S=outputs/samples_final
    run() {   # run <result name> <mask> <command...>
      local name="$1" mask="$2"; shift 2
      if [ -f "$RESULTS_DIR/${name}__${mask}.json" ]; then echo "=== $name / $mask: already done, skipped ==="; return 0; fi
      echo "=== $name / $mask ==="; "$@"
    }
    for mask in one_sided centre square; do   # fast methods first
      for b in grey_fill mirror_paste; do
        run "$b" "$mask" python scripts/run_eval.py --method "$b" --mask "$mask" --n "$NF" --image-size "$SIZE" --save-dir "$S/${b}_${mask}"
      done
      run stylegan_noninversion "$mask" python scripts/m3_stylegan_noninversion.py eval --ckpt checkpoints/comod_128.pt --mask "$mask" --n "$NF" --K 3 --batch 32 --image-size "$SIZE" --save-dir "$S/stylegan_noninversion_${mask}"
      for v in 04a 04b 04c_tol; do
        run "mirror_$v" "$mask" python scripts/m4_mirror_conditioned.py eval --ckpt "checkpoints/mirror_${v}_128.pt" --name "mirror_$v" --mask "$mask" --n "$NF" --K 3 --batch 32 --image-size "$SIZE" --save-dir "$S/mirror_${v}_${mask}"
      done
    done
    for mask in one_sided centre square; do   # slow methods
      run repaint_uvit "$mask" python scripts/m5_repaint.py eval --ckpt "$U" --name repaint_uvit --mask "$mask" --n "$NS" --K "$K" --image-size "$SIZE" --resamples "$RESAMPLES" --save-dir "$S/repaint_uvit_${mask}"
      run mirror_guided_repaint_uvit "$mask" python scripts/m6_mirror_guided_repaint.py eval --ckpt "$U" --lam 0.02 --guide-frac 0.2 --name mirror_guided_repaint_uvit --mask "$mask" --n "$NS" --K "$K" --image-size "$SIZE" --resamples "$RESAMPLES" --save-dir "$S/mirror_guided_repaint_uvit_${mask}"
    done ;;
  ablate_mirror)    # Does 1a really use the mirror? Same faces, mirror channels blanked or taken from another face.
    export RESULTS_DIR=outputs/results_final
    for mask in one_sided square centre; do
      for ab in blank shuffled; do
        echo "=== mirror_04a, mirror $ab / $mask ==="
        python scripts/m4_mirror_conditioned.py eval --ckpt checkpoints/mirror_04a_128.pt --name "mirror_04a_${ab}" --ablate "$ab" --mask "$mask" --n "${N_FAST:-1500}" --K 3 --batch 32 --image-size "$SIZE"
      done
    done ;;
  timing_study)     # Method 2a: WHEN to nudge, and HOW STRONGLY. One-sided holes, N faces, K fills, the SAME random noise
    # (SEED) for every run, so all differences come from the nudge alone. Results: outputs/results_timing.
    #   all      = every step                 first50 = first 50% of the steps    last50 = last 50%
    #   current  = last 20% (the setting in the main results table)
    #   tedit    = until Asyrp's t_edit (measured by diffusion_timeline.py), normal update
    #   asyrp    = until t_edit + Asyrp's asymmetric update (the full Asyrp recipe)
    # Two jobs can share the work, e.g.  SCHEDULES="all first50 last50" TIMING_EXTRAS=0  and  SCHEDULES="current tedit asyrp".
    # TIMING_EXTRAS=1 (default) also measures the timeline, runs plain RePaint, records the trajectories and draws the figures.
    U="${UVIT_CKPT:-checkpoints/uvit_128.pt}"; RD=outputs/results_timing; SD=outputs/samples_timing; SEED="${SEED:-0}"
    LAMS="${LAMS:-0.02 0.05 0.1 0.3 1.0}"; SCHEDS="${SCHEDULES:-all first50 last50 current tedit asyrp}"
    TL=outputs/diffusion_timeline.json
    one() {   # one <result name> <extra args...>
      local name="$1"; shift
      if [ -f "$RD/${name}__one_sided.json" ]; then echo "=== $name: already done, skipped ==="; return 0; fi
      echo "=== $name ==="
      RESULTS_DIR="$RD" python scripts/m6_mirror_guided_repaint.py eval --ckpt "$U" --seed "$SEED" --name "$name" \
        --mask one_sided --n "$N" --K "$K" --image-size "$SIZE" --resamples "$RESAMPLES" --save-dir "$SD/${name}_one_sided" "$@"
    }
    if [ "${TIMING_EXTRAS:-1}" = 1 ]; then
      [ -f "$TL" ] || python scripts/diffusion_timeline.py --n 64 --every 10
      one m6t_repaint --lam 0
    fi
    for sched in $SCHEDS; do
      case "$sched" in
        all)     ARGS="--guide-when late --guide-frac 1.0" ;;
        first50) ARGS="--guide-when early --guide-frac 0.5" ;;
        last50)  ARGS="--guide-when late --guide-frac 0.5" ;;
        current) ARGS="--guide-when late --guide-frac 0.2" ;;
        tedit|asyrp)
          until [ -f "$TL" ]; do echo "waiting for $TL (made by the job with TIMING_EXTRAS=1)"; sleep 60; done
          F=$(python -c "import json; print(json.load(open('$TL'))['guide_frac'])")
          ARGS="--guide-when early --guide-frac $F"; [ "$sched" = asyrp ] && ARGS="$ARGS --asymmetric" ;;
        *) echo "unknown schedule $sched"; exit 2 ;;
      esac
      for lam in $LAMS; do one "m6t_${sched}_l${lam}" --lam "$lam" $ARGS; done
    done
    if [ "${TIMING_EXTRAS:-1}" = 1 ]; then
      for lam in ${TRAJ_LAMS:-0.1 1.0}; do python scripts/diffusion_trajectory.py --lam "$lam" --resamples "$RESAMPLES"; done
      python scripts/make_timing_figures.py
    fi ;;
  train_mirror_04c_tol) # Method 1c: mirror input + TOLERANT symmetry loss (rough shapes only), trained exactly like 1b
    # (same weight SYM, same number of steps), then evaluated: 48 faces for the pictures + the final 1,500 faces.
    acquire_lock mirror_04c_tol
    python scripts/m4_mirror_conditioned.py train --symmetry "${SYM:-0.1}" --symmetry-mode tolerant --image-size "$SIZE" \
      --max-hours 200 --max-steps "$TARGET_STEPS" --ckpt checkpoints/mirror_04c_tol_128.pt
    rm -rf "$LOCKDIR"; trap - EXIT INT TERM
    for mask in one_sided centre square; do
      echo "=== mirror_04c_tol / $mask (48 faces) ==="
      python scripts/m4_mirror_conditioned.py eval --ckpt checkpoints/mirror_04c_tol_128.pt --name mirror_04c_tol --mask "$mask" --n 48 --K 3 --image-size "$SIZE" --save-dir "outputs/samples/mirror_04c_tol_${mask}"
      echo "=== mirror_04c_tol / $mask (final) ==="
      RESULTS_DIR=outputs/results_final python scripts/m4_mirror_conditioned.py eval --ckpt checkpoints/mirror_04c_tol_128.pt --name mirror_04c_tol --mask "$mask" --n "${N_FAST:-1500}" --K 3 --batch 32 --image-size "$SIZE"
    done ;;
  *) echo "unknown stage: $STAGE"; exit 2 ;;
esac
