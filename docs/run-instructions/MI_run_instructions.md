# Running the fine-grained MI experiments: team instructions

Text version of `MI_run_instructions.docx` by Ghazal Rahmani (file dated Nov 16, 2026). Wording unchanged.

TEAM INSTRUCTIONS

Running the fine-grained MI experiments

Two scripts, run from a terminal on a machine with a GPU

There are two scripts. One person runs the baseline and the other runs the personalized pipeline. Both scripts use exactly the same trials, folds and random seeds, so their results can be compared directly once both runs are finished.

Please do not edit the scripts. Changing the seeds, the number of epochs or the folds in one script breaks the comparison with the other.

## Who runs what

|  | Baseline (ShallowConvNet) | Personalized pipeline |
| --- | --- | --- |
| Script | run_shallow_all.py | run_personalized.py |
| Data folders needed | datasetpaper_4_40hz_MIonly | datasetpaper_4_40hz_MIonly, fixationcrossbaseline_0.5_3hz_MIonly, fixationcrossbaseline_8_30hz_MIonly |
| GPUs | One | One or more (one process per GPU) |
| Results folder it creates | mi_cmp_baseline | mi_cmp_personalized |

## Step 1. Set up (both people)

Download the data folders you need from our shared folder on Drive to the machine you will run on. Each folder holds 18 files, one per subject. The 4–40 Hz folder is about 1.5 GB; the other two are about 3 GB each.

Put the folders inside one directory. This directory is your data root. Keep the folder and file names exactly as they are on Drive:

    MI_data/                                    <- your data root
      datasetpaper_4_40hz_MIonly/
        subject1_eeg_epochs_4_40hz_250hz.npz
        ...
        subject18_eeg_epochs_4_40hz_250hz.npz
      fixationcrossbaseline_0.5_3hz_MIonly/     <- personalized only
      fixationcrossbaseline_8_30hz_MIonly/      <- personalized only
Install the Python packages. PyTorch must be a version with GPU (CUDA) support.

    pip install torch numpy pandas scipy scikit-learn
Check that the GPU is visible. The second command should print True and the name of the GPU.

    nvidia-smi
    python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
Tell the scripts where your data root is. Use the full path. Do this in every new terminal session, before running a script.

    export MI_DRIVE_ROOT=/full/path/to/MI_data
If your machine uses a job scheduler such as SLURM, put the same commands in your job script instead of typing them on the login node.

## Step 2a. Run the baseline (ShallowConvNet)

This trains one ShallowConvNet for each of the 28 movement pairs, for all 18 subjects, at four window lengths. It uses one GPU and takes several hours.

Go to the folder that holds the script and set the data root.

    cd /path/to/scripts
    export MI_DRIVE_ROOT=/full/path/to/MI_data
Start the run in the background, so it keeps going if your connection drops.

    nohup python run_shallow_all.py > baseline.log 2>&1 &
Watch the progress. Pressing Ctrl+C stops the watching, not the run.

    tail -f baseline.log
The run is finished when the log shows ALL 28 PAIRS COMPLETE.

If the run is interrupted, run the command in step 2 again. Finished pairs and subjects are skipped automatically.

## Step 2b. Run the personalized pipeline

For each subject and fold, this picks the best settings for that subject and then trains the same 28 pair models as the baseline. The work is split into 90 units that can be spread across GPUs.

Go to the folder that holds the script and set the data root.

    cd /path/to/scripts
    export MI_DRIVE_ROOT=/full/path/to/MI_data
Run the quick test first. It takes a few minutes and checks that the three data folders line up.

    MI_SMOKE=1 python run_personalized.py --shard 0 --num-shards 90
You should see trial-order check passed and then one line starting with [1/1] S1 F0. If you instead get an error about the band folders not holding the same trials, stop and tell Ghazal.

Delete the test output. Its numbers are meaningless.

    rm -r "$MI_DRIVE_ROOT/mi_cmp_personalized_SMOKE"
Check how many GPUs you have with nvidia-smi, then start one process per GPU. For four GPUs:

    for i in 0 1 2 3; do
      CUDA_VISIBLE_DEVICES=$i nohup python run_personalized.py \
          --shard $i --num-shards 4 > shard$i.log 2>&1 &
    done
For a different number of GPUs, change both the list 0 1 2 3 and the number after --num-shards. With two GPUs, for example, use 0 1 and --num-shards 2. With a single GPU:

    nohup python run_personalized.py > shard0.log 2>&1 &
Watch the progress. Each process is finished when its log ends with finished in ... min.

    tail -f shard0.log
When every process has finished, build the summary files. This step does not need a GPU.

    python run_personalized.py --merge
If the run is interrupted, run the command in step 4 again with the same numbers. Finished units are skipped automatically.

The comparison table against the baseline is printed in step 6 only if the baseline results folder is in the same data root. If it is not, that is fine: the comparison will be produced once both results folders are in the shared Drive folder.

## Step 3. After the run: move the results to Drive

You do not need to save anything yourself. The scripts write their results automatically while they run, into a new folder inside your data root:

| Script | Results folder |
| --- | --- |
| run_shallow_all.py | MI_data/mi_cmp_baseline |
| run_personalized.py | MI_data/mi_cmp_personalized |

When your run is done, move the whole results folder into our shared folder on Drive.

Move the folder as it is. Do not rename it or the files inside it.

Also upload your log files (baseline.log or shard0.log, shard1.log, and so on). They record the GPU model and PyTorch version.

Do not upload the data folders again, and do not upload the _SMOKE test folder.

If your data root is itself inside a Google Drive folder on your machine, the results are already on Drive, but they still need to be moved into the shared folder.

## If something goes wrong

| What you see | What to do |
| --- | --- |
| An error saying no subject*_eeg_epochs_*.npz files were found, or a list of 0 subjects | The data root is not set or is wrong. Run echo $MI_DRIVE_ROOT and ls $MI_DRIVE_ROOT; you should see the data folders. |
| An error saying the band folders do not hold the same trials in the same order | Stop and send the full message to Ghazal. Do not try to work around it. |
| The first line of the log says device=cpu or gpu=cpu | The GPU is not visible to PyTorch. Check nvidia-smi and that PyTorch was installed with CUDA support. |
| An error that mentions deterministic algorithms | Send the full message to Ghazal. Do not switch the setting off, because results would stop being reproducible. |
| The run stopped: lost connection, time limit, machine restart | Start it again with the same command. It continues from where it stopped. |

For anything else, send the last 30 lines of the log to Ghazal:

    tail -n 30 baseline.log
