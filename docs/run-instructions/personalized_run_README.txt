PERSONALIZED RUN: INSTRUCTIONS
==============================
This replaces all earlier instructions. Follow the steps in order.

In all commands, /path/to/data is the folder that contains the three band
folders and the baseline result folders.


FILES IN THIS FOLDER
--------------------
run_personalized.py      main script. UPDATED: replace the version you have.
submit_personalized.sh   starts one arm on 4 GPUs
trim_extra_trials.py     fixes the extra trials in subjects 1 and 5
check_folds.py           fingerprint of the data and folds (optional check)
compare_to_baseline.py   final comparison against the 4 baseline runs

IMPORTANT: use the run_personalized.py from this folder, not the older copy.
The old one runs a different search.


WHAT CHANGED IN run_personalized.py
-----------------------------------
- The baseline configuration (4-40 Hz, standard ShallowConvNet, no alignment)
  is now always one of the candidates. A subject only moves away from it when
  another configuration is clearly better on validation.
- The final choice is scored on 256 trials (cross-validation inside the
  training data) instead of 64.
- Nothing was removed from the search. All 24 configurations are still tried.
- No test trial is used for any choice.


STEP 1. SETUP
-------------
1. Put the five files in one folder on Perlmutter.
2. The data folder must contain:
     datasetpaper_4_40hz_MIonly
     fixationcrossbaseline_0.5_3hz_MIonly
     fixationcrossbaseline_8_30hz_MIonly
     mi_cmp_baseline
     mi_cmp_baseline_seed100042
     mi_cmp_baseline_seed200042
     mi_cmp_baseline_seed300042
3. Open submit_personalized.sh, set MI_DRIVE_ROOT to the data folder, and
   check that the account and queue lines are right for you.
4. If the data folder already has any mi_cmp_personalized... or
   mi_cmp_fixed... folders from earlier attempts (including ones ending in
   _SMOKE), rename or remove them. The script skips work it finds finished,
   so old folders would hide the new code.


STEP 2. FIX SUBJECTS 1 AND 5
----------------------------
Decision: go with your fix. The 4-40 Hz folder is the reference (the baseline
ran on it), so the extra trials are dropped from the other two bands.
  subject 1: trials 160 to 199 (0-based), one extra 40-trial run
  subject 5: trial 200 (0-based), one extra trial

1. Dry run, writes nothing:

       python trim_extra_trials.py /path/to/data

   It should print "labels match 4-40 exactly" for all four files and list
   which arrays will be trimmed. Every per-trial array (data, labels,
   onsets, ...) should be under "trimmed". If something looks wrong, stop.

2. Apply:

       python trim_extra_trials.py /path/to/data --apply

The script never touches the 4-40 Hz folder and deletes nothing. The original
files are moved to a subfolder named _untrimmed_originals.


STEP 3. TIME-ALIGNMENT CHECK
----------------------------
The 4-40 Hz files and the other two bands seem to come from different export
pipelines. For a few subjects, please confirm:

a) All three bands have the same number of samples per trial
   (1,000 samples at 250 Hz).
b) The correlation between the 4-40 Hz and 8-30 Hz versions of the same trial
   peaks at zero time shift (cross-correlate along time, report the lag of
   the peak).

Why: each trial follows a 2-second video cue. If the other bands started even
slightly earlier than the 4-40 Hz epochs, the personalized model could see cue
information the baseline never saw, and the comparison would not be fair.

If (a) or (b) fails, stop and tell Ghazal before running anything.


STEP 4. SMOKE TEST
------------------
       export MI_DRIVE_ROOT=/path/to/data
       MI_SMOKE=1 python run_personalized.py

It should print "trial-order check passed: 18 subjects x 3 bands" and finish
in a few minutes. Smoke numbers mean nothing. They only show the code runs.

Optional: python check_folds.py /path/to/data/datasetpaper_4_40hz_MIonly
and send the last line (OVERALL) to Ghazal.


STEP 5. LAUNCH THE THREE ARMS
-----------------------------
Submit all three at once. They are independent and write to separate folders.

       sbatch submit_personalized.sh --arm fixed --no-ea     # sanity check
       sbatch submit_personalized.sh                         # arm A
       sbatch submit_personalized.sh --init 8class           # arm B

Each command starts 4 jobs with one GPU each (12 jobs in total).

  sanity check   the baseline configuration run through this script.
                 Must reproduce the baseline numbers.
  arm A          personalized, with the baseline fallback
  arm B          the same as A, and each pair model starts from an 8-class
                 model trained on the same fold's training trials

If you cannot run 12 jobs at once, run the sanity check and arm A first,
then arm B.

If a job is killed or runs out of time, submit the same command again. It
skips whatever is already finished.

Expected time: roughly 3 to 4 hours per arm on 4 GPUs for A and B, less for
the sanity check. This is an estimate, not a measurement. The job script asks
for 12 hours to be safe.


STEP 6. MERGE AND COMPARE
-------------------------
When the jobs of an arm have finished:

       export MI_DRIVE_ROOT=/path/to/data
       python run_personalized.py --arm fixed --no-ea --merge
       python run_personalized.py --merge
       python run_personalized.py --init 8class --merge

Check the sanity arm first. In the table it prints, max_abs_cell_diff should
be 0.0 (or very close to 0 if your GPU model is not an A100). If it is not,
tell Ghazal: the results of arms A and B cannot be trusted until this is
understood.

If the sanity merge prints "No baseline results", run this instead. The gain
should be 0.0 in all four windows:

       cd /path/to/data
       python compare_to_baseline.py mi_cmp_fixed_noea mi_cmp_baseline

Then compare arms A and B against the 4 baseline runs:

       cd /path/to/data
       python compare_to_baseline.py mi_cmp_personalized mi_cmp_baseline mi_cmp_baseline_seed100042 mi_cmp_baseline_seed200042 mi_cmp_baseline_seed300042
       python compare_to_baseline.py mi_cmp_personalized_ft8 mi_cmp_baseline mi_cmp_baseline_seed100042 mi_cmp_baseline_seed200042 mi_cmp_baseline_seed300042


WHAT TO SEND GHAZAL
-------------------
- the dry-run output from step 2 and the results of step 3
- everything printed in step 6
- these three result folders, complete:
    mi_cmp_fixed_noea
    mi_cmp_personalized
    mi_cmp_personalized_ft8


RULES
-----
- Use the pytorch/2.8.0 module, the same one the baseline used. The job
  script already loads it.
- Do not change the seed or any settings inside run_personalized.py.
- Do not add options other than the ones shown above.
- submit_personalized.sh and the updated run_personalized.py were tested on
  made-up data on a CPU, not on Perlmutter. If something fails right away,
  send the error.
