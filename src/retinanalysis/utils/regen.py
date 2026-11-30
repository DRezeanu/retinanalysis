from scipy.ndimage import gaussian_filter
from scipy.io import loadmat
import tqdm
import pandas as pd
import os
import cv2
from typing import Optional
from retinanalysis.classes.response import MEAResponseBlock, SCResponseBlock
import numpy as np
from warnings import warn

def get_n_frames_spatial_noise(df_epochs: pd.DataFrame, d_display: dict):
    ls_unique_frames = []
    ls_repeat_frames = []

    df_epochs = df_epochs.reset_index(drop=True)
    exp_name = df_epochs.at[0, 'exp_name']
    exp_date = int(exp_name[:8])

    if d_display['mode'] == 'pattern':
        resolved_rate = _resolve_pattern_mode_framerate(d_display)
        time_multiple = max(resolved_rate/d_display['stage_frame_rate'], 1)
        stage_frame_rate = d_display['stage_frame_rate']

        if df_epochs.at[0, 'epoch_parameters']['frameDwell'] != 1:
            raise ValueError(
                'Pattern mode frame dwell must be 1. This indicates a '
                f'parsing error with {df_epochs.at[0, "exp_name"]} block {df_epochs.at[0, "block_id"]}'
            )
        
        if df_epochs.at[0, 'epoch_parameters']['chromaticClass'] != 'achromatic':
            raise ValueError(
                'Pattern mode chromaticClass must be achromatic. This indicates a '
                f'parsing error with {df_epochs.at[0, "exp_name"]} block {df_epochs.at[0, "block_id"]}'
            )

    for e_idx in df_epochs.index:
        fts = df_epochs.at[e_idx, "frame_times_ms"]
        epoch_params = df_epochs.at[e_idx, "epoch_parameters"]

        pre_time = epoch_params["preTime"]
        stim_time = epoch_params["stimTime"]
        unique_time = epoch_params["uniqueTime"]
        repeat_time = epoch_params["repeatTime"]

        if d_display['mode'] == 'pattern':

            # Option (a), we need to derive from state.time

            # Before the 'pattern mode fix' commit applied 2026_09_08 pattern mode never showed
            # repeat frames because the previous version switched between unique and repeat using
            # the check if time (in seconds) <= obj.uniqueTime (in milliseconds). This has now been
            # fixed to if time <= obj.uniqueTime*1e-3
            if exp_date < 20260908:
                n_unique = (
                    np.floor((pre_time + stim_time) * time_multiple * stage_frame_rate / 1e3) #type: ignore
                    - np.floor(pre_time * stage_frame_rate / 1e3) #type: ignore
                ).astype(int)
                n_repeat = int(0)
            else:
                n_unique =  (
                    np.floor((pre_time + unique_time) * stage_frame_rate * 1e-3) #type: ignore
                    - np.floor(pre_time * stage_frame_rate * 1e-3) #type: ignore
                ).astype(int)

                n_repeat = (
                    np.floor((pre_time + stim_time) * time_multiple * #type: ignore
                        stage_frame_rate * 1e-3) #type: ignore
                        - np.floor((pre_time + unique_time) * stage_frame_rate #type: ignore
                            * 1e-3)
                ).astype(int)
        else:
            saved_u = epoch_params.get("unique_frames")
            saved_r = epoch_params.get("repeat_frames")
            if saved_u is not None:
                # Option (b), we have saved out repeat and unique frames actually used
                n_unique, n_repeat = int(saved_u), int(saved_r)
            else:
                # Option (c), warn about ambiguity, fall back to current behavior
                warn(
                    "Frame counts are approximate because of mixed state.frame and state.time "
                    "behavior. Using best guess."
                )
                n_unique = len(
                    np.where(
                        np.logical_and(
                            (fts > pre_time),
                            (fts <= pre_time + unique_time)
                        )
                    )[0]
                )

                n_repeat = len(
                        np.where(
                        np.logical_and(
                            (fts > pre_time + unique_time),
                            (fts <= pre_time + unique_time + repeat_time)
                        )
                    )[0]
                )

        ls_unique_frames.append(n_unique)
        ls_repeat_frames.append(n_repeat)

    return ls_unique_frames, ls_repeat_frames

def get_spatial_noise_frame_sequence(
    df_epochs: pd.DataFrame,
    d_display: dict
) -> tuple[list, list]:
    """Function that recovers a frame sequence from a frames_per_image array, accounting
    for dropped frames. The frame squence is an index array [0, 1,2,3,4] for a healthy epoch
    and [0,1,2,2,3,4] for one where there was a drop between frame two and three, so frame 2
    was shown twice. See comments for how this affects pattern mode.

    Args:
        df_epochs (DataFrame): Standard df_epochs dataframe contained inside every StimBlock
            object. Contains epoch-indexed metadata about the stimulus. 

        d_display (dict): Standard d_display dictionary contained inside very StimBlock
            object. Contains info about the display (type, frame rate, etc.)

    Returns:
        frame_sequences (list): One sequence per epoch, in a nested list. 

        dropped_frames (list): One list per epoch, indicating the index of a render that was held.
            This will be a list of empty lists if no epochs had dropped renders.
    """

    df_epochs = df_epochs.reset_index(drop=True)

    frames_per_image = df_epochs['frames_per_image'].to_list()


    upsample_rate = d_display['upsample_rate']

    # Get frame sequence, tracking dropped frames
    frame_sequences = []
    dropped_frames = []
    for e_fpi in frames_per_image:
        # Pull indices where we have a dropped frame, per the frames_per_image list.
        drop_idx = np.where(e_fpi>1)[0]

        # The more technically correct name for frames_per_image: number of screen refreshes per 
        # rendered 24-bit image from GPU. Append one because this was generated with a diff
        refreshes_per_render = np.append(e_fpi, 1)
        n_renders = len(refreshes_per_render)

        # In pattern mode at frame rates above 60, there is more than one displayed image drawn
        # per image. At 120, two 12-bit images are packed into the one 24-bit output. At 240, four 
        # 6-bit images are packed into 24, etc. Multiplying by sample rate and reshaping gives us 
        # the number of draws per render. This line creates the appropriate number of draws given
        # the pattern rate and then reshapes them so every row has one 'sequence'.
        # For 120Hz pattern mode: [[0,1], [2,3], [4,5]]... etc.
        draws_per_render = np.arange(n_renders * upsample_rate).reshape(n_renders, upsample_rate)

        # Transform this into a sequence index. In pattern mode at 120Hz, values are shown as
        # [[0,1],[2,3],[4,5]] with each internal list representing one render (two draws per render).
        # A dropped frame reshows the full sequence, in order, so you get [[0,1], [0,1], [2,3]] and 
        # NOT [[0,1], [1,2], [3,4]]. This line repeats the draws per render refreshes_per_render-times, 
        # and then unravels them back into appropriate order. This way the plain draws_per_render becomes
        # a true sequence index
        seq_idx = np.repeat(draws_per_render, refreshes_per_render, axis=0).ravel()

        frame_sequences.append(seq_idx.tolist())
        dropped_frames.append(drop_idx.tolist())

    return frame_sequences, dropped_frames


def make_spatial_noise(
    df_epochs: pd.DataFrame,
    d_display: dict,
    crop_fraction: float | None = None,
    crop_window: dict | None = None,
    canvas_size: tuple | None = None,
):
    """Main spatial noise regeneration function that calls all other helpers. Takes
    df_epochs and d_display from a StimBlock object, runs get_spatial_noise_frames()
    and returns a dictionary with frames, a frame sequence, dropped frame indices, 
    jitter steps, and canvas size.

    Args:
        df_epochs (pd.DataFrame): Standard df_epochs dataframe contained in all 
            retinanalysis StimBlock objects

        d_display (dict): Dictionary of display parameters contained in all
            retinanalysis StimBlock and ResponseBlock objects

        crop_fraction (float, Optional): a linear crop fraction between 0 and 1 that crops
            the frame to this percentage in both x and y. e.g. 1.0 is the full image, 0.75
            will generate 75% of the image, and 0.25 will generate 25% of the image, cropping
            evenly towards the center. Default is None (i.e. no crop).

        crop_window (dict, Optional): a dict with keys "center_row", "center_col",
            "n_rows", "n_cols" used to crop the output. Default is None. 

        canvas_size (tuple, Optional): a tuple describing the size of the display canvas in 
            (height, width) orientation. 

    Returns:
        d_out (dict): Dictionary with keys "frames" "frame_sequence", "dropped_frames", "steps"
            and "canvas_size".
            - frames: uint8 array of frames actually produced by Stage. To recover contrast units,
                convert to float, divide by 255, multiply by 2 and subtract 1.
            - frame_sequence: index sequence that describes which frame was shown in each frame time
                slot
            - dropped_frames: indices of dropped frames in frame monitor space
            - steps: jitter steps for each time point
            - rows: tuple that describes the rows covered by the stimulus. (0, numYChecks) when no crop.
            - cols: tuple that describes the columns covered by the stimulus. (0, numXChecks) when no crop.
            - canvas_size: The canvas size in pixels in orientation (height, width)

    Raises:
        ValueError:
            If both crop_fraction and crop_window are provided. User can only provide one.
    """

    
    # Pull list of unique and repeat frames per epoch
    ls_unique_frames, ls_repeat_frames = get_n_frames_spatial_noise(df_epochs, d_display)

    # Pull the frame sequence and frame drops from the raw frame indices
    # stored in df_epochs
    frame_sequence, drops = get_spatial_noise_frame_sequence(
        df_epochs=df_epochs,
        d_display=d_display,
    )

    # Collect epoch block params
    block_params = _get_spatial_noise_block_params(
        df_epochs=df_epochs,
        d_display=d_display,
        canvas_size=canvas_size,
    )

    # Build crop window
    rows, cols = _resolve_crop_window(
        numXChecks=block_params['numXChecks'],
        numYChecks=block_params['numYChecks'],
        crop_fraction=crop_fraction,
        crop_window=crop_window,
    )
    
    # Resolve pre frames
    pre_frames = _get_spatial_noise_pre_frames(
        df_epochs=df_epochs,
        d_display=d_display
    )

    # If all epochs are same length, pre-allocate a numpy array.
    # Otherwise warn and create an empty list.
    epoch_lengths = {len(fs) for fs in frame_sequence}
    n_epochs = len(df_epochs.index)
    if len(epoch_lengths) == 1:
        frames = np.full(
            (n_epochs, int(list(epoch_lengths)[0]), int(rows[1]-rows[0]), int(cols[1]-cols[0]), 3),
            128,
            dtype=np.uint8,
        )
    else:
        warn(
            'Not all epochs have same number of frames. Returning list '
            'of Numpy arrays instead.',
            stacklevel=2,
        )
        frames = []

    # Iterate over epochs
    ls_steps = []
    for i, e_idx in tqdm.tqdm(list(enumerate(df_epochs.index)), desc = f"Regenerating {n_epochs} epochs: ", leave = False):
        d_e_params = df_epochs.at[e_idx, "epoch_parameters"]

        d_meta = _build_spatial_noise_epoch_dict(
            epoch_params = d_e_params,
            block_params = block_params,
            unique_frames = ls_unique_frames[i],
            repeat_frames = ls_repeat_frames[i],
            rows = rows,
            cols = cols,
        )

        e_frames, e_steps = _get_spatial_noise_events(**d_meta)

        ft_idx = np.asarray(frame_sequence[i])
        generation_idx = ft_idx - pre_frames[i]
        mask = (generation_idx >= 0) & (generation_idx < (ls_unique_frames[i] + ls_repeat_frames[i]))

        # Note, presented now includes pre_frames, steps does not
        if isinstance(frames, np.ndarray):
            frames[i][mask] = e_frames[np.minimum(generation_idx[mask] // d_meta['frameDwell'], len(e_frames) - 1)]
        else:
            presented = np.full((len(ft_idx),) + e_frames.shape[1:], 128, dtype=np.uint8)
            presented[mask] = e_frames[np.minimum(generation_idx[mask] // d_meta['frameDwell'], len(e_frames) - 1)]
            frames.append(presented) 

        ls_steps.append(e_steps)

    # Check for ragged step lengths
    step_lengths = {len(e_steps) for e_steps in ls_steps}
    if len(step_lengths) == 1:
        steps = np.array(ls_steps)
    else:
        warn(
            'Not all epochs have same number of jitter events. Returning list '
            'of Numpy arrays instead.',
            stacklevel=2,
        )
        steps = ls_steps

    d_out = {
        "frames": frames,                   # Per epoch, all frames, including pre_frames
        "frame_sequence" : frame_sequence,  # Per epoch, each slot is a frame time index
        "dropped_frames" : drops,           # Per epoch, frame time index followed by a drop
        "steps": steps,                     # One entry per EVENT
        "rows" : rows,
        "cols" : cols,
        "canvas_size": canvas_size,
    }

    return d_out


def lcr_video_device_um_to_pix(um_value: float, micronsPerPixel: float) -> int:
    # Rounding like in LCRVideoDevice.m
    pix_value = np.round(um_value / micronsPerPixel).astype(int)
    return pix_value


def get_spatial_noise_frames(
    numXStixels: int,
    numYStixels: int,
    numXChecks: int,
    numYChecks: int,
    gridSizeUm: float,
    chromaticClass: str,
    unique_frames: int,
    repeat_frames: int,
    stepsPerStixel: int,
    seed: int,
    frameDwell: int,
    gaussianFilter: bool = False,
    filterSdStixels: float = 1.0,
    canvasSize: tuple | None = None,
    micronsPerPixel: float | None = None,
    repeating_seed: int | None = None,
    rows: tuple | None = None,
    cols: tuple | None = None,
):
    """
    Wrapper function that calls _get_spatial_noise_events() and then applies
    frameDwell expansion on top of it. Originally from symphony_data, the function
    has been expanded and debugged significantly on 09/13/2026
    Args:
        numXStixels: number of stixels in the x direction.
        numYStixels: number of stixels in the y direction.
        numXChecks: number of checks in the x direction.
        numYChecks: number of checks in the y direction.
        chromaticClass: chromatic class of the stimulus.
        numFrames: number of frames in the stimulus.
        stepsPerStixel: number of steps per stixel.
        seed: seed for the random number generator.
        frameDwell: number of frames to dwell on each frame.

    Returns:
        stimulus: 4D array of frames (n_frames, x, y, n_colors) as uint8 array.
        steps: jitter steps to apply when stepsPerStixel > 0
    """
    stimulus, steps = _get_spatial_noise_events(
        numXStixels=numXStixels,
        numYStixels=numYStixels,
        numXChecks=numXChecks,
        numYChecks=numYChecks,
        gridSizeUm=gridSizeUm,
        chromaticClass=chromaticClass,
        unique_frames=unique_frames,
        repeat_frames=repeat_frames,
        stepsPerStixel=stepsPerStixel,
        seed=seed,
        frameDwell=frameDwell,
        gaussianFilter=gaussianFilter,
        filterSdStixels=filterSdStixels,
        canvasSize=canvasSize,
        micronsPerPixel=micronsPerPixel,
        repeating_seed=repeating_seed,
        rows=rows,
        cols=cols,
    )

    if rows is None:
        rows = (0, numYChecks)
    if cols is None:
        cols = (0, numXChecks)

    n_rows = rows[1]-rows[0]
    n_cols = cols[1]-cols[0]
    
    # Deal with the frame dwell.
    if frameDwell > 1:
        numFrames = unique_frames + repeat_frames
        last_event = stimulus.shape[0] - 1
        stim = np.full((numFrames, n_rows, n_cols, 3), 128, dtype=np.uint8)
        for k in range(numFrames):
            idx = min(k // frameDwell, last_event)
            stim[k, :, :, :] = stimulus[idx, :, :, :]
        stimulus = stim

    return stimulus, steps


# Functions for PresentImages protocol
def load_and_process_img(
    str_img,
    screen_size=np.array([1140, 1824]),  # rows, cols
    magnification_factor=8,
    ds_factor: int = 3,
    rescale: bool = True,
    verbose: bool = False,
    bg: float = 0.0,
):
    img = cv2.imread(str_img, cv2.IMREAD_GRAYSCALE)
    screen_size = screen_size.astype(int)

    img_size = np.array(img.shape)

    scene_size = img_size * magnification_factor
    scene_size = scene_size.astype(int)
    if verbose:
        print(f"Loaded image size: {img_size}")
        print(f"Scene size: {scene_size}")
    # Scale image to scene size with linear interpolation
    img_resized = cv2.resize(
        img, tuple(scene_size[::-1]), interpolation=cv2.INTER_LINEAR
    )

    # scene_position = screen_size / 2
    scene_position = scene_size / 2
    if verbose:
        print(f"Image resized size: {img_resized.shape}")
        print(f"Scene position: {scene_position}")
        print(f"Img dtype: {img_resized.dtype}")

    frame = np.zeros(screen_size, dtype=img_resized.dtype)
    frame += np.uint8(bg)

    x_vals = np.arange(-screen_size[1] / 2, screen_size[1] / 2)
    y_vals = np.arange(-screen_size[0] / 2, screen_size[0] / 2)
    x_idx = np.round(scene_position[1] + x_vals).astype(int)
    y_idx = np.round(scene_position[0] + y_vals).astype(int)

    x_good = (x_idx >= 0) & (x_idx < scene_size[1])  # & (x_idx < screen_size[1])
    y_good = (y_idx >= 0) & (y_idx < scene_size[0])  # & (y_idx < screen_size[0])

    assign_idx = np.ix_(np.where(y_good)[0], np.where(x_good)[0])
    frame[assign_idx] = img_resized[y_idx[y_good], :][:, x_idx[x_good]]

    # Downsample by ds factor
    if ds_factor > 1:
        ds_shape = np.array(frame.shape) // ds_factor
        if verbose:
            print(f"Downsampling by {ds_factor} to shape {ds_shape}")
        ds_shape = ds_shape.astype(int)
        frame = cv2.resize(frame, tuple(ds_shape[::-1]), interpolation=cv2.INTER_LINEAR)

    if rescale:
        # Convert from (0,255) to (-1, 1)
        frame = (frame.astype(np.float32) / 255.0) * 2 - 1

    return frame


def get_image_paths_across_epochs(
    df_epochs: pd.DataFrame, n_actual_imgs_per_epoch: Optional[int] = None
):
    # Each epoch has multiple images with associated name and folder
    # Return a 2D (epoch, images) array of paths to images.
    all_image_names = get_df_dict_vals(df_epochs, "imageName")
    all_image_names = np.stack([x.split(",") for x in all_image_names])

    all_image_folders = get_df_dict_vals(df_epochs, "folder")
    all_image_folders = np.stack([x.split(",") for x in all_image_folders])
    n_epochs = len(all_image_names)
    print(f"Found {n_epochs} epochs metadata, each with: ")
    num_imgs_across_epochs = [len(x) for x in all_image_names]
    num_folders_across_epochs = [len(x) for x in all_image_folders]

    # Assert all are identical
    assert np.all(np.array(num_imgs_across_epochs) == num_imgs_across_epochs[0]), (
        "Not all epochs have same number of images!"
    )
    assert np.all(
        np.array(num_folders_across_epochs) == num_folders_across_epochs[0]
    ), "Not all epochs have same number of folders!"
    assert num_imgs_across_epochs[0] == num_folders_across_epochs[0], (
        "Number of image names and folders do not match!"
    )
    print(f"{num_imgs_across_epochs[0]} images per epoch")

    if n_actual_imgs_per_epoch is not None:
        print(f"Using {n_actual_imgs_per_epoch} images per epoch as specified.")
        all_image_names = all_image_names[:, :n_actual_imgs_per_epoch]
        all_image_folders = all_image_folders[:, :n_actual_imgs_per_epoch]

    # Populate full paths = 'folder/name'
    all_image_paths = np.zeros(all_image_names.shape, dtype=object)
    for i in range(n_epochs):
        for j in range(all_image_names.shape[1]):
            str_path = os.path.join(all_image_folders[i, j], all_image_names[i, j])
            all_image_paths[i, j] = str_path

    return all_image_paths


def get_old_presentimages_transitions(
    df_epochs: pd.DataFrame, frame_rate=59, stride=1, pre_flash_time=0.25, verbose=True
):
    # Method for old versions of PresentImages protocol that used state.time for transitions.
    n_trials = len(df_epochs)
    pre_time = df_epochs.at[0, "epoch_parameters"]["preTime"] * 1e-3
    flash_time = df_epochs.at[0, "epoch_parameters"]["flashTime"] * 1e-3
    gap_time = df_epochs.at[0, "epoch_parameters"]["gapTime"] * 1e-3
    tail_time = df_epochs.at[0, "epoch_parameters"]["tailTime"] * 1e-3
    stim_time = df_epochs.at[0, "epoch_parameters"]["stimTime"] * 1e-3

    total_time = pre_time + stim_time + tail_time

    total_frames = np.round(frame_rate * total_time).astype(int)
    frame_time = 1 / frame_rate

    # Generate state.time for each frame
    state_time = np.arange(0, total_frames * frame_time, frame_time)

    n_flashes = int(np.floor(stim_time / (flash_time + gap_time)))

    pre_bins = (state_time < pre_time).sum() * stride
    stim_bins = (
        (state_time >= pre_time) & (state_time < pre_time + stim_time)
    ).sum() * stride
    tail_bins = (state_time >= pre_time + stim_time).sum() * stride

    total_bins = pre_bins + stim_bins + tail_bins

    state_time -= pre_time
    ls_flash_bins = np.zeros((n_trials, n_flashes), dtype=int)
    ls_gap_bins = np.zeros((n_trials, n_flashes), dtype=int)
    for i in range(n_trials):
        for j in range(n_flashes):
            flash_bins = (
                (state_time >= j * (flash_time + gap_time))
                & (state_time <= (j * (flash_time + gap_time) + flash_time))
            ).sum()
            flash_bins = flash_bins * stride
            gap_bins = (
                (state_time >= (j * (flash_time + gap_time) + flash_time))
                & (state_time < (j + 1) * (flash_time + gap_time))
            ).sum()
            gap_bins = gap_bins * stride
            # ls_flash_bins.append(flash_bins)
            # ls_gap_bins.append(gap_bins)
            ls_flash_bins[i, j] = flash_bins
            ls_gap_bins[i, j] = gap_bins

    upper_lim = np.max(ls_flash_bins) + np.max(ls_gap_bins)
    # pre_flash_time must be min of pre_time and input
    pre_flash_time = min(pre_flash_time, pre_time)

    pre_flash_bins = np.round(pre_flash_time * frame_rate).astype(int) * stride

    final_bins = upper_lim + pre_flash_bins

    if verbose:
        print(
            f"Total time: {total_time}s, Total frames: {total_frames}, Frame time: {frame_time:.4f}s"
        )
        print(f"Made state time of shape {state_time.shape}")
        print(f"Number of flashes: {n_flashes}")
        print(f"Pre bins: {pre_bins}, Stim bins: {stim_bins}, Tail bins: {tail_bins}")
        print(f"Total bins: {total_bins}")
        print(f"Unique flash bins: {np.unique(ls_flash_bins, return_counts=True)}")
        print(f"Unique gap bins: {np.unique(ls_gap_bins, return_counts=True)}")
        print(f"Pre flash time: {pre_flash_time:.4f}s")
        print(f"Pre flash bins: {pre_flash_bins}")

    d_out = {
        "n_trials": n_trials,
        "n_flashes": n_flashes,
        "pre_bins": pre_bins,
        "stim_bins": stim_bins,
        "tail_bins": tail_bins,
        "final_bins": final_bins,
        "pre_flash_bins": pre_flash_bins,
        "flash_bins": np.unique(ls_flash_bins)[0],
        "ls_flash_bins": np.array(ls_flash_bins),
        "ls_gap_bins": np.array(ls_gap_bins),
    }
    return d_out


def compute_image_onset_offset_frames(
    n_epochs, imgs_per_epoch, pre_frames, epoch_flash_frames, epoch_gap_frames
):
    # Utility for computing PresentImages img onset and offset frames
    img_onset_frames = np.zeros((n_epochs, imgs_per_epoch), dtype=int)
    img_offset_frames = np.zeros((n_epochs, imgs_per_epoch), dtype=int)

    for i in range(n_epochs):
        img_onset_frames[i, 0] = pre_frames
        img_offset_frames[i, 0] = pre_frames + epoch_flash_frames[i, 0]

        for j in range(imgs_per_epoch - 1):
            n_frames_for_img = epoch_flash_frames[i, j] + epoch_gap_frames[i, j]
            img_onset_frames[i, j + 1] = img_onset_frames[i, j] + n_frames_for_img
            img_offset_frames[i, j + 1] = (
                img_onset_frames[i, j + 1] + epoch_flash_frames[i, j + 1]
            )

    return img_onset_frames, img_offset_frames


def get_present_images_transitions(
    df_epochs: pd.DataFrame, rb: MEAResponseBlock | SCResponseBlock
):
    # Get stage_frame_rate
    stage_frame_rates = get_df_dict_vals(df_epochs, "frameRate")

    # Check there's only one stage frame rate.
    if len(np.unique(stage_frame_rates)) > 1:
        raise ValueError(
            f"Multiple stage frame rates found: {np.unique(stage_frame_rates)}. Please ensure all epochs have the same stage_frame_rate."
        )
    else:
        print(f"Using stage frame rate: {stage_frame_rates[0]} Hz")
    stage_frame_rate = stage_frame_rates[0]

    # Get epoch block parameters.
    pre_time = get_df_dict_vals(df_epochs, "preTime")[0]
    stim_time = get_df_dict_vals(df_epochs, "stimTime")[0]
    imgs_per_epoch = get_df_dict_vals(df_epochs, "imagesPerEpoch")[0]
    imgs_per_epoch = int(imgs_per_epoch)

    # Check if 'flashFrames' key exists. If not, use method for old protocol version.
    if "flashFrames" not in df_epochs.at[0, "epoch_parameters"].keys():
        print(
            "flashFrames key not found in epoch_parameters. Using old method for transition bins."
        )
        d_bins = get_old_presentimages_transitions(
            df_epochs, frame_rate=stage_frame_rate, stride=1, verbose=True
        )
        epoch_flash_frames = d_bins["ls_flash_bins"]
        epoch_gap_frames = d_bins["ls_gap_bins"]

    else:
        # Frame counts for each epoch
        epoch_flash_frames = get_df_dict_vals(df_epochs, "flashFrames")
        epoch_gap_frames = get_df_dict_vals(df_epochs, "gapFrames")

        # It's constant for every flash in newer versions, so repeat it imgs_per_epoch times
        epoch_flash_frames = np.repeat(
            np.array(epoch_flash_frames)[:, np.newaxis], imgs_per_epoch, axis=1
        )
        epoch_gap_frames = np.repeat(
            np.array(epoch_gap_frames)[:, np.newaxis], imgs_per_epoch, axis=1
        )

    # Ensure ints
    epoch_flash_frames = epoch_flash_frames.astype(int)
    epoch_gap_frames = epoch_gap_frames.astype(int)

    pre_frames = np.floor(pre_time * 1e-3 * stage_frame_rate).astype(int)
    # Correct for LCR Stage error of missing first frame by subtracting 1 frame
    pre_frames -= 1
    print(f"Using {pre_frames} pre frames, {stage_frame_rate} Hz stage frame rate.")
    print(
        f"Protocol had {imgs_per_epoch} images per epoch, {np.unique(epoch_flash_frames)} flash frames, {np.unique(epoch_gap_frames)} gap frames."
    )

    n_epochs = len(df_epochs)

    img_onset_frames, img_offset_frames = compute_image_onset_offset_frames(
        n_epochs, imgs_per_epoch, pre_frames, epoch_flash_frames, epoch_gap_frames
    )
    # Check if all images were shown or if last few weren't due to state.time duration.
    for i in range(n_epochs):
        n_frames = len(rb.d_timing["frameTimesMs"][i])
        n_expected_stim_frames = np.floor(stim_time / 1e3 * stage_frame_rate).astype(
            int
        )

        # There should at least be this many stim frames, otherwise something went really wrong with delivery or frame time detection.
        if n_frames < n_expected_stim_frames:
            raise ValueError(
                f"Epoch {i} had only {n_frames} frames, but expected {n_expected_stim_frames} frames for {stim_time} s stimulus time at {stage_frame_rate} Hz stage frame rate."
            )

        # Check if last image offset is within the expected number of frames.
        last_img_offset = img_offset_frames[i, -1]
        if last_img_offset > n_expected_stim_frames:
            # Find last image offset that fits within the available frames.
            last_img_idx = np.where(img_offset_frames[i] <= n_expected_stim_frames)[0][
                -1
            ]

            # Reset imgs_per_epoch to last img index.
            imgs_per_epoch = last_img_idx + 1
            print(
                f"\nDue to state.time duration and visibility controller, {n_expected_stim_frames} frames were visible."
            )
            print(
                f"But last image offset frame {last_img_offset} exceeds {n_expected_stim_frames} frames."
            )
            print(f"Epoch {i} thus only showed {imgs_per_epoch} images.")
            print(
                f"Assuming {imgs_per_epoch} is the correct number of images per epoch for all epochs.\n"
            )

            # Recompute onset/offset frames based on new imgs_per_epoch
            img_onset_frames, img_offset_frames = compute_image_onset_offset_frames(
                n_epochs,
                imgs_per_epoch,
                pre_frames,
                epoch_flash_frames,
                epoch_gap_frames,
            )
        break

    # Get image paths of shape [epoch, images]
    all_image_paths = get_image_paths_across_epochs(
        df_epochs, n_actual_imgs_per_epoch=imgs_per_epoch
    )
    u_image_paths, u_repeats = np.unique(all_image_paths.flatten(), return_counts=True)
    repeats = np.unique(u_repeats)
    # if len(repeats) > 1:
    # raise NotImplementedError(f'Found images with different number of repeats: {repeats}. Please ensure all images have the same number of repeats.')
    # repeats = repeats[0]
    print(f"Found {len(u_image_paths)} unique images.")
    print(f"Found {repeats} repeats across all images.")
    print(f"These are named: {u_image_paths[0]} - {u_image_paths[-1]}")

    # Convert frame times ms to samples
    frame_times_samples = []
    avg_frame_rates = []
    for i in range(n_epochs):
        e_fts = rb.d_timing["frameTimesMs"][i]
        e_fts = np.array(e_fts)
        e_fts *= rb.amp_sample_rate / 1000
        e_fts = np.round(e_fts).astype(int)
        frame_times_samples.append(e_fts)

        avg_frame_rate = rb.amp_sample_rate / np.mean(np.diff(e_fts))
        avg_frame_rates.append(avg_frame_rate)

    # Compute average frame rate, mainly for logging.
    avg_frame_rate = np.mean(avg_frame_rates)
    print(f"Average empirical frame rate: {avg_frame_rate:.4f} Hz")

    split_image_paths = []
    split_onset_samples = []
    split_offset_samples = []
    split_epoch_idx = []
    for i in range(n_epochs):
        for j in range(imgs_per_epoch):
            # Indexing explanation
            # eg-if 15 pre_frames, index 14 gives onset of last pre frame,
            # index 15 gives onset of first flash frame
            t_onset = frame_times_samples[i][img_onset_frames[i, j]]
            t_offset = frame_times_samples[i][img_offset_frames[i, j]]

            split_image_paths.append(all_image_paths[i, j])
            split_onset_samples.append(t_onset)
            split_offset_samples.append(t_offset)
            split_epoch_idx.append(i)

    split_image_paths = np.array(split_image_paths)
    split_onset_samples = np.array(split_onset_samples)
    split_offset_samples = np.array(split_offset_samples)
    split_epoch_idx = np.array(split_epoch_idx)

    # Convert onset and offset samples to ms.
    split_onset_ms = split_onset_samples / rb.amp_sample_rate * 1000
    split_offset_ms = split_offset_samples / rb.amp_sample_rate * 1000

    d_out = {
        "all_image_paths": all_image_paths,  # 2D array of shape (n_epochs, n_images)
        "repeats": repeats,  # Unique numbers of repeats across images
        # Rest are 1D arrays of shape (n_epochs * n_images,) with data for each image trial.
        "u_image_paths": u_image_paths,
        "trial_image_paths": split_image_paths,
        "trial_onset_samples": split_onset_samples,
        "trial_offset_samples": split_offset_samples,
        "trial_onset_ms": split_onset_ms,
        "trial_offset_ms": split_offset_ms,
        "trial_epoch_idx": split_epoch_idx,
    }
    return d_out


def load_all_present_images(
    df_epochs: pd.DataFrame,
    d_display: dict,
    rb: MEAResponseBlock | SCResponseBlock,
    str_parent_path: str | None = None,
    ds_mu: float = 10.0,
    b_only_timing: bool = False,
) -> dict:
    """
    Load all unique flashed images and their onset/offset timing.

    Return dictionary with 'unique_images' array and 'image_names' list.

    Args:
        df_epochs (pd.DataFrame): Dataframe of epoch-block metadata.
        rb (MEAResponseBlock | SCResponseBlock): Responseblock with d_timing and amp_sample_rate
        str_parent_path (str, optional): Parent directory to images.
        ds_mu (float, optional): Downscale images to these um-sized pixels. Defaults to 10.0.
        b_only_timing (bool, optional): Return only transition timing. Defaults to False.

    Raises:
        ValueError: If multiple magnification factors are found across epochs.

    Returns:
        dict: Dictionary with:
            - 'all_image_paths': (n_images,) Full paths to images.
            - 'u_image_paths': (n_unique_images,) Unique image paths.
            - 'repeats': (n_unique_images,) number of repeats for each unique image.
            - 'trial_image_paths': (n_trials,) image paths for each individual image flash.
            - 'trial_onset_samples': (n_trials,)  image flash onsets in samples
            - 'trial_offset_samples': (n_trials,) image flash offsets in samples.
            - 'trial_onset_ms': (n_trials,) image flash onsets in ms
            - 'trial_offset_ms': (n_trials,) image flash offsets in ms.
            - 'trial_epoch_idx': (n_trials,) epoch index for each individual image flash.
            - 'image_data': (n_images, rows, cols) array of images.
            - 'd_display_params': Dictionary with display parameters.
    """
    # Get transition timing and associated image paths.
    d_transitions = get_present_images_transitions(df_epochs, rb)
    if b_only_timing:
        return d_transitions

    if str_parent_path is None:
        raise ValueError("str_parent_path must be provided if b_only_timing is False.")

    # Get display parameters.
    d_epoch_params = df_epochs.iloc[0]["epoch_parameters"]
    # Check for magFactor consistency across epochs
    mag_factors = [
        row["epoch_parameters"]["magnificationFactor"]
        for _, row in df_epochs.iterrows()
    ]
    u_mag_factors = np.unique(mag_factors)
    if len(u_mag_factors) > 1:
        raise ValueError(
            f"Multiple magnification factors found: {u_mag_factors}. Please ensure all epochs have the same magnificationFactor."
        )

    # Get screen size in (rows, cols)
    screen_size = np.array(d_epoch_params["canvasSize"]).astype(int)[::-1]
    print(f"Found screen size: {screen_size} (rows, cols).")
    d_display_params = {
        "screen_size": screen_size,
        "magnification_factor": d_epoch_params["magnificationFactor"],
        "mu_per_pix": d_epoch_params["micronsPerPixel"],
        "ds_mu": ds_mu,
    }
    d_display_params["ds_pix"] = int(
        d_display_params["ds_mu"] / d_display_params["mu_per_pix"]
    )
    d_display_params["ds_screen_size"] = (
        d_display_params["screen_size"] / d_display_params["ds_pix"]
    ).astype(int)

    print(
        f"Using {ds_mu} um pixel size, {d_display_params['ds_pix']} pixels per um, "
        f"{d_display_params['ds_screen_size']} resampled screen size"
    )

    # Load all images at desired downsampling factor.
    all_images = []
    u_image_paths = d_transitions["u_image_paths"]
    for str_path in tqdm.tqdm(u_image_paths, desc="Loading images"):
        str_full_path = os.path.join(str_parent_path, str_path)
        img = load_and_process_img(
            str_full_path,
            screen_size=d_display_params["screen_size"],
            magnification_factor=d_display_params["magnification_factor"],
            ds_factor=d_display_params["ds_pix"],
        )
        all_images.append(img)
    all_images = np.array(all_images)

    d_output = d_transitions
    d_output["image_data"] = all_images
    d_output["d_display_params"] = d_display_params

    return d_output


def make_variable_mean_bars(
    df_epochs: pd.DataFrame,
    d_display: dict,
    exp_name: str,
    str_pkg_dir: str,
    b_lines_only: bool = True,
    b_noise_only: bool = True,
    str_generator_dir=None,
):
    if str_generator_dir is None:
        str_generator_dir = str_pkg_dir

    exp_date = int(exp_name[:8])
    import matlab.engine  # type: ignore

    print("Starting matlab engine for stim regen.")
    eng = matlab.engine.start_matlab()
    eng.addpath(str_pkg_dir)
    print("Started engine and added pkg to path.")
    preTime = matlab.double(df_epochs.loc[0, "preTime"])
    tailTime = matlab.double(df_epochs.loc[0, "tailTime"])
    stimTime = matlab.double(df_epochs.loc[0, "stimTime"])
    noiseSeeds = matlab.double([df_epochs.loc[i, "noiseSeed"] for i in df_epochs.index])
    numChecksXs = matlab.double(
        [df_epochs["epoch_parameters"][i]["numChecksX"] for i in df_epochs.index]
    )
    backgroundIntensity = matlab.double(
        [df_epochs.loc[0, "epoch_parameters"]["backgroundIntensity"]]
    )
    frameDwell = matlab.double([df_epochs.loc[0, "epoch_parameters"]["frameDwell"]])
    binaryNoise = matlab.double([df_epochs.loc[0, "epoch_parameters"]["binaryNoise"]])
    noiseStdv = matlab.double([df_epochs.loc[0, "epoch_parameters"]["noiseStdv"]])
    backgroundFrameDwells = matlab.double(
        [
            df_epochs.loc[i, "epoch_parameters"]["backgroundFrameDwell"]
            for i in df_epochs.index
        ]
    )
    pairedBars = matlab.double([df_epochs.loc[0, "epoch_parameters"]["pairedBars"]])
    startDims = matlab.double(
        [df_epochs.loc[i, "epoch_parameters"]["startDim"] for i in df_epochs.index]
    )
    trackEnds = matlab.double(
        [df_epochs.loc[i, "epoch_parameters"]["trackEnd"] for i in df_epochs.index]
    )
    trackFrames = matlab.double([df_epochs.loc[0, "epoch_parameters"]["trackFrames"]])
    numChecksYs = matlab.double(
        [df_epochs["epoch_parameters"][i]["numChecksY"] for i in df_epochs.index]
    )
    if b_noise_only:
        low_means = matlab.double([0.5 for _ in df_epochs.index])
        high_means = matlab.double([0.5 for _ in df_epochs.index])
        print("Using 0.5 means for noise only regen.")
    else:
        low_means = matlab.double(
            [df_epochs.loc[i, "epoch_parameters"]["lowMean"] for i in df_epochs.index]
        )
        high_means = matlab.double(
            [df_epochs.loc[i, "epoch_parameters"]["highMean"] for i in df_epochs.index]
        )
        print(
            f"Using epoch low/high means for regen, first epoch: {low_means[0]}, {high_means[0]}"
        )
    numChecksYs = matlab.double(
        [df_epochs["epoch_parameters"][i]["numChecksY"] for i in df_epochs.index]
    )
    # if exp_date < 20250806:
    if b_lines_only:
        _, line_mat = eng.util.regenerateVariableMeanBars(
            b_lines_only,
            exp_date,
            noiseSeeds,
            numChecksXs,
            preTime,
            stimTime,
            tailTime,
            backgroundIntensity,
            frameDwell,
            binaryNoise,
            noiseStdv,
            low_means,
            high_means,
            backgroundFrameDwells,
            pairedBars,
            startDims,
            trackEnds,
            trackFrames,
            numChecksYs,
            nargout=2,
        )
    else:
        stimulus, line_mat = eng.util.regenerateVariableMeanBars(
            b_lines_only,
            exp_date,
            noiseSeeds,
            numChecksXs,
            preTime,
            stimTime,
            tailTime,
            backgroundIntensity,
            frameDwell,
            binaryNoise,
            noiseStdv,
            low_means,
            high_means,
            backgroundFrameDwells,
            pairedBars,
            startDims,
            trackEnds,
            trackFrames,
            numChecksYs,
            nargout=2,
        )
        stimulus = np.array(stimulus)
    line_mat = np.array(line_mat)
    eng.quit()

    trackEnds_arr = [
        df_epochs.loc[i, "epoch_parameters"]["trackEnd"] for i in df_epochs.index
    ]
    trackFrame = int(df_epochs.loc[0, "epoch_parameters"]["trackFrames"])

    stim_transitions = []
    for e_idx in df_epochs.index:
        # interval = df_epochs.at[e_idx, 'backgroundFrameDwell']
        interval = df_epochs["epoch_parameters"][e_idx]["backgroundFrameDwell"]
        preFrames = int(np.round(60 * df_epochs.at[e_idx, "preTime"] / 1e3))
        frame_transitions_ls = []
        if trackEnds_arr[e_idx]:
            for i in range(preFrames + 1, line_mat.shape[1] - trackFrame + 1):
                if (i - preFrames) % interval == 0:
                    frame_transitions_ls.append(i - 1)  # adjust to 0-indexing
        else:
            for i in range(preFrames + 1, line_mat.shape[1]):
                if (i - preFrames) % interval == 0:
                    frame_transitions_ls.append(i - 1)  # adjust to 0-indexing
        stim_transitions.append(frame_transitions_ls)

    increment_frames = []
    decrement_frames = []
    for e_idx in df_epochs.index:
        interval = df_epochs["epoch_parameters"][e_idx]["backgroundFrameDwell"]
        preFrames = int(np.round(60 * df_epochs.at[e_idx, "preTime"] / 1e3))
        startsDim = df_epochs["epoch_parameters"][e_idx]["startDim"]
        if startsDim:
            increment_frames.append(stim_transitions[e_idx][::2])
            decrement_frames.append(stim_transitions[e_idx][1::2])
        else:
            increment_frames.append(stim_transitions[e_idx][1::2])
            decrement_frames.append(stim_transitions[e_idx][::2])

    if b_lines_only:
        d_output = {
            "line_mat": line_mat,
            "stim_transitions": stim_transitions,
            "increment_frames": increment_frames,
            "decrement_frames": decrement_frames,
        }
    else:
        d_output = {
            "stim_frames": stimulus,
            "line_mat": line_mat,
            "stim_transitions": stim_transitions,
            "increment_frames": increment_frames,
            "decrement_frames": decrement_frames,
        }
    return d_output


def make_bars_and_gain(
    df_epochs: pd.DataFrame,
    d_display: dict,
    exp_name: str,
    str_pkg_dir: str,
    b_lines_only: bool = True,
):

    exp_date = int(exp_name[:8])
    # noiseType option added on 2026-09-23, before it's gaussian
    if exp_date  < 20260923:
        noiseType = 'gaussian'
    else:
        noiseType = df_epochs["epoch_parameters"][0]['noiseType']
    print(f'Regenerating with detected noiseType: {noiseType}')    
    # Before 20260929, uniform dist seed was not recoverable
    if noiseType == 'uniform' and exp_date < 20260929:
        raise ValueError(f'For {exp_date} uniform noise seed is not recoverable! Unless you can somehow uncover the seed sequence on Rig C...')

    import matlab.engine  # type: ignore

    print("Starting matlab engine for stim regen.")
    eng = matlab.engine.start_matlab()
    eng.addpath(str_pkg_dir)
    print("Started engine and added pkg to path.")
    preTime = matlab.double(df_epochs.loc[0, "preTime"])
    tailTime = matlab.double(df_epochs.loc[0, "tailTime"])
    stimTime = matlab.double(df_epochs.loc[0, "stimTime"])
    noiseSeeds = matlab.double([df_epochs.loc[i, "noiseSeed"] for i in df_epochs.index])
    numChecksXs = matlab.double(
        [df_epochs["epoch_parameters"][i]["numChecksX"] for i in df_epochs.index]
    )
    backgroundIntensity = matlab.double(
        [df_epochs.loc[0, "epoch_parameters"]["backgroundIntensity"]]
    )
    frameDwell = matlab.double([df_epochs.loc[0, "epoch_parameters"]["frameDwell"]])
    binaryNoise = matlab.double([df_epochs.loc[0, "epoch_parameters"]["binaryNoise"]])
    noiseStdv = matlab.double([df_epochs.loc[0, "epoch_parameters"]["noiseStdv"]])

    pairedBars = matlab.double([df_epochs.loc[0, "epoch_parameters"]["pairedBars"]])
    startDims = matlab.double(
        [df_epochs.loc[i, "epoch_parameters"]["startDim"] for i in df_epochs.index]
    )
    trackEnds = matlab.double(
        [df_epochs.loc[i, "epoch_parameters"]["trackEnd"] for i in df_epochs.index]
    )
    trackFrames = matlab.double([df_epochs.loc[0, "epoch_parameters"]["trackFrames"]])
    numChecksYs = matlab.double(
        [df_epochs["epoch_parameters"][i]["numChecksY"] for i in df_epochs.index]
    )

    low_means = matlab.double(
        [
            df_epochs.loc[i, "epoch_parameters"]["backgroundIntensity"]
            for i in df_epochs.index
        ]
    )
    high_means = matlab.double(
        [
            df_epochs.loc[i, "epoch_parameters"]["backgroundIntensity"]
            for i in df_epochs.index
        ]
    )
    backgroundFrameDwells = matlab.double([1000 for _ in df_epochs.index])

    numChecksYs = matlab.double(
        [df_epochs["epoch_parameters"][i]["numChecksY"] for i in df_epochs.index]
    )

    if b_lines_only:
        _, line_mat = eng.util.regenerateVariableMeanBars(
            b_lines_only,
            exp_date,
            noiseSeeds,
            numChecksXs,
            preTime,
            stimTime,
            tailTime,
            backgroundIntensity,
            frameDwell,
            binaryNoise,
            noiseType,
            noiseStdv,
            low_means,
            high_means,
            backgroundFrameDwells,
            pairedBars,
            startDims,
            trackEnds,
            trackFrames,
            numChecksYs,
            nargout=2,
        )
    else:
        stimulus, line_mat = eng.util.regenerateVariableMeanBars(
            b_lines_only,
            exp_date,
            noiseSeeds,
            numChecksXs,
            preTime,
            stimTime,
            tailTime,
            backgroundIntensity,
            frameDwell,
            binaryNoise,
            noiseType,
            noiseStdv,
            low_means,
            high_means,
            backgroundFrameDwells,
            pairedBars,
            startDims,
            trackEnds,
            trackFrames,
            numChecksYs,
            nargout=2,
        )
        stimulus = np.array(stimulus)
    line_mat = np.array(line_mat)
    eng.quit()

    trackEnds_arr = [
        df_epochs.loc[i, "epoch_parameters"]["trackEnd"] for i in df_epochs.index
    ]
    trackFrame = int(df_epochs.loc[0, "epoch_parameters"]["trackFrames"])

    gain_trace = regenerate_projector_gain(df_epochs, str_pkg_dir)

    stim_transitions = []
    increment_frames = []
    decrement_frames = []

    for epoch_idx in range(len(df_epochs)):
        stim_transitions.append(np.where(np.diff(gain_trace[epoch_idx, :]) != 0)[0] + 1)
        increment_frames.append(np.where(np.diff(gain_trace[epoch_idx, :]) > 0)[0] + 1)
        decrement_frames.append(np.where(np.diff(gain_trace[epoch_idx, :]) < 0)[0] + 1)

    if b_lines_only:
        d_output = {
            "line_mat": line_mat,
            "gain_trace": gain_trace,
            "stim_transitions": stim_transitions,
            "increment_frames": increment_frames,
            "decrement_frames": decrement_frames,
        }

    else:
        d_output = {
            "stim_frames": stimulus,
            "line_mat": line_mat,
            "gain_trace": gain_trace,
            "stim_transitions": stim_transitions,
            "increment_frames": increment_frames,
            "decrement_frames": decrement_frames,
        }

    return d_output


def regenerate_projector_gain(df_epochs, str_pkg_dir):
    import matlab.engine  # type: ignore

    print("Starting matlab engine for stim regen.")
    eng = matlab.engine.start_matlab()
    eng.addpath(str_pkg_dir)

    preTime = matlab.double(df_epochs.loc[0, "preTime"])
    tailTime = matlab.double(df_epochs.loc[0, "tailTime"])
    stimTime = matlab.double(df_epochs.loc[0, "stimTime"])

    gainValues_arr = []
    stepDurations_arr = []
    for epoch_idx in range(len(df_epochs)):
        gains_epoch = matlab.double(
            [
                df_epochs.loc[epoch_idx, "epoch_parameters"]["projGainMeans"][i]
                for i in range(
                    len(df_epochs.loc[epoch_idx, "epoch_parameters"]["projGainMeans"])
                )
            ]
        )
        stepDurations = matlab.double(
            [
                df_epochs.loc[epoch_idx, "epoch_parameters"]["projStepDurations"][i]
                for i in range(
                    len(
                        df_epochs.loc[epoch_idx, "epoch_parameters"][
                            "projStepDurations"
                        ]
                    )
                )
            ]
        )

        gainValues_arr.append(gains_epoch)
        stepDurations_arr.append(stepDurations)

    upperLimit = matlab.double(1)
    lowerLimit = matlab.double(0)
    sampleRate = matlab.double(df_epochs.loc[0, "epoch_parameters"]["sampleRate"])

    gain_trace = eng.util.regenerateProjectorGain(
        preTime,
        stimTime,
        tailTime,
        stepDurations_arr,
        gainValues_arr,
        upperLimit,
        lowerLimit,
        sampleRate,
        nargout=1,
    )

    gain_trace = np.array(gain_trace)
    return gain_trace


##### THIS IS CURRENTLY SHADOWED BY SAME FUNCTION FURTHER DOWN
##### Can we delete this?
# def make_checkerboard_noise_project(
#     df_epochs: pd.DataFrame,
#     d_display: dict,
#     exp_name: str,
#     str_pkg_dir: str,
#     b_lines_only: bool = True,
#     b_noise_only: bool = True,
# ):
#
#     exp_date = int(exp_name[:8])
#     import matlab.engine  # type: ignore
#
#     print("Starting matlab engine for stim regen.")
#     eng = matlab.engine.start_matlab()
#     eng.addpath(str_pkg_dir)
#     print("Started engine and added pkg to path.")
#     preTime = matlab.double(df_epochs.loc[0, "preTime"])
#     tailTime = matlab.double(df_epochs.loc[0, "tailTime"])
#     stimTime = matlab.double(df_epochs.loc[0, "stimTime"])
#     noiseSeeds = matlab.double([df_epochs.loc[i, "noiseSeed"] for i in df_epochs.index])
#     numChecksXs = matlab.double(
#         [df_epochs["epoch_parameters"][i]["numChecksX"] for i in df_epochs.index]
#     )
#     backgroundIntensity = matlab.double(
#         [df_epochs.loc[0, "epoch_parameters"]["backgroundIntensity"]]
#     )
#     frameDwell = matlab.double([df_epochs.loc[0, "epoch_parameters"]["frameDwell"]])
#     binaryNoise = matlab.double([df_epochs.loc[0, "epoch_parameters"]["binaryNoise"]])
#     noiseStdv = matlab.double([df_epochs.loc[0, "epoch_parameters"]["noiseStdv"]])
#     if b_noise_only:
#         if exp_date < 20250806:
#             backgroundRatios = matlab.double([0 for _ in df_epochs.index])
#         else:
#             backgroundRatios = matlab.double([1.0 for _ in df_epochs.index])
#     else:
#         backgroundRatios = matlab.double(
#             [
#                 df_epochs.loc[i, "epoch_parameters"]["backgroundRatio"]
#                 for i in df_epochs.index
#             ]
#         )
#     backgroundFrameDwells = matlab.double(
#         [
#             df_epochs.loc[i, "epoch_parameters"]["backgroundFrameDwell"]
#             for i in df_epochs.index
#         ]
#     )
#     pairedBars = matlab.double([df_epochs.loc[0, "epoch_parameters"]["pairedBars"]])
#     if b_noise_only:
#         noSplitField = matlab.double([1.0])
#     else:
#         noSplitField = matlab.double(
#             [df_epochs.loc[0, "epoch_parameters"]["noSplitField"]]
#         )
#     contrastJumps = matlab.double(df_epochs.loc[0, "epoch_parameters"]["contrastJumps"])
#     numChecksYs = matlab.double(
#         [df_epochs["epoch_parameters"][i]["numChecksY"] for i in df_epochs.index]
#     )
#     # if exp_date < 20250806:
#     if b_lines_only:
#         stimulus, line_mat, contrast_mat = eng.util.regenerateCheckerboardProject(
#             b_noise_only,
#             exp_date,
#             preTime,
#             tailTime,
#             stimTime,
#             noiseSeeds,
#             numChecksXs,
#             backgroundIntensity,
#             frameDwell,
#             binaryNoise,
#             noiseStdv,
#             backgroundRatios,
#             backgroundFrameDwells,
#             pairedBars,
#             noSplitField,
#             contrastJumps,
#             numChecksYs,
#             nargout=3,
#         )
#     else:
#         stimulus, line_mat, contrast_mat = eng.util.regenerateCheckerboardProject(
#             exp_date,
#             preTime,
#             tailTime,
#             stimTime,
#             noiseSeeds,
#             numChecksXs,
#             backgroundIntensity,
#             frameDwell,
#             binaryNoise,
#             noiseStdv,
#             backgroundRatios,
#             backgroundFrameDwells,
#             pairedBars,
#             noSplitField,
#             contrastJumps,
#             numChecksYs,
#             nargout=3,
#         )
#         stimulus = np.array(stimulus)
#     line_mat = np.array(line_mat)
#     contrast_mat = np.array(contrast_mat)
#     eng.quit()
#
#     canvas_size_pix = df_epochs.loc[0, "epoch_parameters"]["canvasSize"]
#     stixel_size_um = df_epochs.loc[0, "epoch_parameters"]["stixelSize"]
#     mu_per_pix = df_epochs.loc[0, "microns_per_pixel"]
#     canvas_size_stix = (
#         int(np.round(canvas_size_pix[0] * mu_per_pix / stixel_size_um)),
#         int(np.round(canvas_size_pix[1] * mu_per_pix / stixel_size_um)),
#     )
#     stixel_size_pix = int(np.round(stixel_size_um / mu_per_pix))
#     x_offset_pix = df_epochs.loc[0, "epoch_parameters"]["xOffset"]
#     y_offset_pix = df_epochs.loc[0, "epoch_parameters"]["yOffset"]
#     x_offset_stix = int(np.round(x_offset_pix / stixel_size_pix))
#     y_offset_stix = int(np.round(y_offset_pix / stixel_size_pix))
#
#     if not b_lines_only:
#         stimulus_cropped = np.ones_like(stimulus) * int(
#             (255 * df_epochs.loc[0, "epoch_parameters"]["backgroundIntensity"])
#         )
#     lines_cropped = (
#         np.ones_like(line_mat)
#         * df_epochs.loc[0, "epoch_parameters"]["backgroundIntensity"]
#     )
#     if x_offset_pix > 0:
#         offset = np.abs(x_offset_stix)
#         if not b_lines_only:
#             stimulus_cropped[:, offset:, :, :] = stimulus[:, :-offset, :, :]
#         lines_cropped[offset:, :, :] = line_mat[:-offset, :, :]
#     elif x_offset_pix < 0:
#         offset = np.abs(x_offset_stix)
#         if not b_lines_only:
#             stimulus_cropped[:, :-offset, :, :] = stimulus[:, offset:, :, :]
#         lines_cropped[:-offset, :, :] = line_mat[offset:, :, :]
#     else:
#         if not b_lines_only:
#             stimulus_cropped = stimulus
#         lines_cropped = line_mat
#     if y_offset_pix != 0:
#         raise NotImplementedError("Y offset cropping not implemented yet.")
#
#     stim_transitions = []
#     for e_idx in df_epochs.index:
#         # interval = df_epochs.at[e_idx, 'backgroundFrameDwell']
#         interval = df_epochs["epoch_parameters"][e_idx]["backgroundFrameDwell"]
#         preFrames = int(np.round(60 * df_epochs.at[e_idx, "preTime"] / 1e3))
#         frame_transitions_ls = []
#         for i in range(preFrames, lines_cropped.shape[1]):
#             if i - preFrames % interval == 0:
#                 frame_transitions_ls.append(i)
#         stim_transitions.append(frame_transitions_ls)
#
#     if b_lines_only:
#         d_output = {
#             "line_mat": lines_cropped,
#             "contrast_mat": contrast_mat,
#             "stim_transitions": stim_transitions,
#         }
#     else:
#         d_output = {
#             "stim_frames": stimulus_cropped,
#             "line_mat": lines_cropped,
#             "contrast_mat": contrast_mat,
#             "stim_transitions": stim_transitions,
#         }
#     return d_output


def make_doves_perturbation_alpha(
    df_epochs: pd.DataFrame,
    d_display: dict, 
    str_pkg_dir: str,
    exp_name: str,
    b_noise_only: bool = True,
):
    # This protocol was basically bugged before 20250805,
    # So regen only for experiments after that date.
    exp_date = int(exp_name[:8])
    if exp_date < 20250805:
        raise ValueError(
            "Regen for DovesPerturbationAlpha only valid for experiments after 20250805."
        )

    import matlab.engine as engine  # type: ignore

    if not b_noise_only:
        raise NotImplementedError("Noise + Doves not implemented yet.")

    print("Starting matlab engine for stim regen.")
    eng = engine.start_matlab()
    eng.addpath(str_pkg_dir)
    print("Started engine and added pkg to path.")

    n_epochs = len(df_epochs)
    noise_lines_epochs = []
    all_fix_indices_epochs = []
    for e_idx in range(n_epochs):
        seed = get_df_dict_vals(df_epochs, "noiseSeed")[e_idx]
        seed = int(seed)
        # Noise std only used for opacity, not needed for noise generation
        # noise_std = get_df_dict_vals(df_epochs, 'noiseStd')[e_idx]
        # noise_std = float(noise_std)

        # num_checks_x needs to be float bc floor(x/2) in matlab, if int it can be wrong eg-103/2 can give 52, when we want 51.
        num_checks_x = get_df_dict_vals(df_epochs, "numChecksX")[e_idx]
        num_checks_x = float(num_checks_x)

        # Also load and type cast other parameters.
        background_intensity = get_df_dict_vals(df_epochs, "backgroundIntensity")[e_idx]
        background_intensity = float(background_intensity)
        frame_dwell = get_df_dict_vals(df_epochs, "frameDwell")[e_idx]
        frame_dwell = int(frame_dwell)
        binary_noise = get_df_dict_vals(df_epochs, "binaryNoise")[e_idx]
        binary_noise = int(binary_noise)
        paired_bars = get_df_dict_vals(df_epochs, "pairedBars")[e_idx]
        paired_bars = int(paired_bars)
        n_fixations = get_df_dict_vals(df_epochs, "num_fixations")[e_idx]
        pre_time = get_df_dict_vals(df_epochs, "preTime")[e_idx]
        pre_time = float(pre_time)
        stim_time = get_df_dict_vals(df_epochs, "stimTime")[e_idx]
        stim_time = float(stim_time)
        tail_time = get_df_dict_vals(df_epochs, "tailTime")[e_idx]
        tail_time = float(tail_time)

        pre_frames = np.round(60 * pre_time / 1e3).astype(int)
        stim_frames = np.round(60 * stim_time / 1e3).astype(int)
        tail_frames = np.round(60 * tail_time / 1e3).astype(int)
        # print(pre_frames, stim_frames, tail_frames)

        all_fix_indices = np.arange(1, n_fixations + 1)
        n_frames_per_fix = np.ceil(stim_frames / n_fixations).astype(int)
        all_fix_indices = np.repeat(all_fix_indices, n_frames_per_fix)
        all_fix_indices[all_fix_indices > n_fixations] = n_fixations
        all_fix_indices[all_fix_indices < 1] = 1
        pre_indices = np.ones(pre_frames, dtype=int)
        tail_indices = np.ones(tail_frames, dtype=int)
        all_fix_indices = np.concatenate([pre_indices, all_fix_indices, tail_indices])

        ls_input = [
            seed,
            num_checks_x,
            pre_time,
            stim_time,
            tail_time,
            background_intensity,
            frame_dwell,
            binary_noise,
            1.0,
            1.0,
            1,
            paired_bars,
            0,
            0,
        ]
        # print(f'Calling matlab function with inputs: {ls_input}')
        noise_lines = eng.util.getCheckerboardProjectLines(*ls_input, nargout=1)

        noise_lines = np.array(noise_lines)
        noise_lines_epochs.append(noise_lines)
        all_fix_indices_epochs.append(all_fix_indices)

    eng.quit()
    print("Matlab engine stopped.")

    # Apply jitter
    shifts_epochs = []
    for e_idx in range(n_epochs):
        mu_per_pix = get_df_dict_vals(df_epochs, "micronsPerPixel")[e_idx]
        num_checks_x = get_df_dict_vals(df_epochs, "numChecksX")[e_idx]
        num_checks_x = int(num_checks_x)
        stixel_size_um = get_df_dict_vals(df_epochs, "stixelSize")[e_idx]
        stixel_size_pix = stixel_size_um / mu_per_pix
        grid_size_um = get_df_dict_vals(df_epochs, "gridSize")[e_idx]
        grid_size_pix = grid_size_um / mu_per_pix
        steps_per_stixel = np.max(
            [np.round(stixel_size_pix / grid_size_pix), 1]
        ).astype(int)
        stixel_shift_pix = np.round(stixel_size_pix / steps_per_stixel).astype(int)
        print(
            f"Stixel size: {stixel_size_um} um, grid size: {grid_size_um} um, steps per stixel: {steps_per_stixel}, stixel shift: {stixel_shift_pix} pix"
        )
        if steps_per_stixel <= 1:
            continue

        frame_dwell = get_df_dict_vals(df_epochs, "frameDwell")[e_idx]
        frame_dwell = int(frame_dwell)

        seed = get_df_dict_vals(df_epochs, "noiseSeed")[e_idx]
        seed = int(seed)
        np.random.seed(seed)

        # (stixel, frames)
        noise_lines = noise_lines_epochs[e_idx]
        # Upsample by steps_per_stixel
        upsample_size = (int(num_checks_x * steps_per_stixel), noise_lines.shape[1])
        # Upsample to pixel space
        # upsample_size = (int(np.round(num_checks_x * stixel_size_pix)), noise_lines.shape[1])
        print(f"Upsampling noise lines to {upsample_size}")
        noise_lines = cv2.resize(
            noise_lines, upsample_size[::-1], interpolation=cv2.INTER_NEAREST
        )

        n_frames = noise_lines.shape[1]
        shifts = []
        # Start frame count at 2 bc shift for count 1 is skipped in protocol
        for f_count in range(2, n_frames + 1):
            if f_count % frame_dwell == 0:
                x_shift_stix = np.round(
                    np.random.rand() * (steps_per_stixel - 1)
                ).astype(int)
                shifts.append(x_shift_stix)
                # If in pixel space, would multiply by stixel_shift_pix
                # x_shift_stix = int(x_shift_stix * stixel_shift_pix)
                if x_shift_stix == 0:
                    continue
                noise_lines[x_shift_stix:, f_count - 1] = noise_lines[
                    :-x_shift_stix, f_count - 1
                ]
        noise_lines_epochs[e_idx] = noise_lines
        shifts_epochs.append(shifts)
    noise_lines_epochs = np.array(noise_lines_epochs)
    all_fix_indices_epochs = np.array(all_fix_indices_epochs)
    shifts_epochs = np.array(shifts_epochs)
    d_output = {
        "noise_lines": noise_lines_epochs,  # (epochs, stixels*steps_per_stixel, frames)
        "all_fix_indices": all_fix_indices_epochs,
        "d_stim_timing": {
            "pre_time": pre_time,
            "stim_time": stim_time,
            "tail_time": tail_time,
            "pre_frames": pre_frames,
            "stim_frames": stim_frames,
            "tail_frames": tail_frames,
        },
        "shifts": shifts_epochs,  # (epochs, frames-1)
    }

    return d_output


def make_checkerboard_noise_project(
    df_epochs: pd.DataFrame,
    d_display: dict,
    exp_name: str,
    str_pkg_dir: str,
    b_lines_only: bool = True,
    b_noise_only: bool = True,
):
    exp_date = int(exp_name[:8])
    import matlab.engine  # type: ignore

    print("Starting matlab engine for stim regen.")
    eng = matlab.engine.start_matlab()
    eng.addpath(str_pkg_dir)
    print("Started engine and added pkg to path.")
    preTime = matlab.double(df_epochs.loc[0, "preTime"])
    tailTime = matlab.double(df_epochs.loc[0, "tailTime"])
    stimTime = matlab.double(df_epochs.loc[0, "stimTime"])
    noiseSeeds = matlab.double([df_epochs.loc[i, "noiseSeed"] for i in df_epochs.index])
    numChecksXs = matlab.double(
        [df_epochs["epoch_parameters"][i]["numChecksX"] for i in df_epochs.index]
    )
    backgroundIntensity = matlab.double(
        [df_epochs.loc[0, "epoch_parameters"]["backgroundIntensity"]]
    )
    frameDwell = matlab.double([df_epochs.loc[0, "epoch_parameters"]["frameDwell"]])
    binaryNoise = matlab.double([df_epochs.loc[0, "epoch_parameters"]["binaryNoise"]])
    noiseStdv = matlab.double([df_epochs.loc[0, "epoch_parameters"]["noiseStdv"]])
    if b_noise_only:
        if exp_date < 20250806:
            backgroundRatios = matlab.double([0 for _ in df_epochs.index])
        else:
            backgroundRatios = matlab.double([1.0 for _ in df_epochs.index])
    else:
        backgroundRatios = matlab.double(
            [
                df_epochs.loc[i, "epoch_parameters"]["backgroundRatio"]
                for i in df_epochs.index
            ]
        )
    backgroundFrameDwells = matlab.double(
        [
            df_epochs.loc[i, "epoch_parameters"]["backgroundFrameDwell"]
            for i in df_epochs.index
        ]
    )
    pairedBars = matlab.double([df_epochs.loc[0, "epoch_parameters"]["pairedBars"]])
    if b_noise_only:
        noSplitField = matlab.double([1.0])
    else:
        noSplitField = matlab.double(
            [df_epochs.loc[0, "epoch_parameters"]["noSplitField"]]
        )
    contrastJumps = matlab.double(df_epochs.loc[0, "epoch_parameters"]["contrastJumps"])
    numChecksYs = matlab.double(
        [df_epochs["epoch_parameters"][i]["numChecksY"] for i in df_epochs.index]
    )
    # if exp_date < 20250806:
    if b_lines_only:
        stimulus, line_mat, contrast_mat = eng.util.regenerateCheckerboardProject(
            b_noise_only,
            exp_date,
            preTime,
            tailTime,
            stimTime,
            noiseSeeds,
            numChecksXs,
            backgroundIntensity,
            frameDwell,
            binaryNoise,
            noiseStdv,
            backgroundRatios,
            backgroundFrameDwells,
            pairedBars,
            noSplitField,
            contrastJumps,
            numChecksYs,
            nargout=3,
        )
    else:
        stimulus, line_mat, contrast_mat = eng.util.regenerateCheckerboardProject(
            exp_date,
            preTime,
            tailTime,
            stimTime,
            noiseSeeds,
            numChecksXs,
            backgroundIntensity,
            frameDwell,
            binaryNoise,
            noiseStdv,
            backgroundRatios,
            backgroundFrameDwells,
            pairedBars,
            noSplitField,
            contrastJumps,
            numChecksYs,
            nargout=3,
        )
        stimulus = np.array(stimulus)
    line_mat = np.array(line_mat)
    contrast_mat = np.array(contrast_mat)
    eng.quit()

    canvas_size_pix = df_epochs.loc[0, "epoch_parameters"]["canvasSize"]
    stixel_size_um = df_epochs.loc[0, "epoch_parameters"]["stixelSize"]
    mu_per_pix = df_epochs.loc[0, "microns_per_pixel"]
    canvas_size_stix = (
        int(np.round(canvas_size_pix[0] * mu_per_pix / stixel_size_um)),
        int(np.round(canvas_size_pix[1] * mu_per_pix / stixel_size_um)),
    )
    stixel_size_pix = int(np.round(stixel_size_um / mu_per_pix))
    x_offset_pix = df_epochs.loc[0, "epoch_parameters"]["xOffset"]
    y_offset_pix = df_epochs.loc[0, "epoch_parameters"]["yOffset"]
    x_offset_stix = int(np.round(x_offset_pix / stixel_size_pix))
    y_offset_stix = int(np.round(y_offset_pix / stixel_size_pix))

    if not b_lines_only:
        stimulus_cropped = np.ones_like(stimulus) * int(
            (255 * df_epochs.loc[0, "epoch_parameters"]["backgroundIntensity"])
        )
    lines_cropped = (
        np.ones_like(line_mat)
        * df_epochs.loc[0, "epoch_parameters"]["backgroundIntensity"]
    )
    if x_offset_pix > 0:
        offset = np.abs(x_offset_stix)
        if not b_lines_only:
            stimulus_cropped[:, offset:, :, :] = stimulus[:, :-offset, :, :]
        lines_cropped[offset:, :, :] = line_mat[:-offset, :, :]
    elif x_offset_pix < 0:
        offset = np.abs(x_offset_stix)
        if not b_lines_only:
            stimulus_cropped[:, :-offset, :, :] = stimulus[:, offset:, :, :]
        lines_cropped[:-offset, :, :] = line_mat[offset:, :, :]
    else:
        if not b_lines_only:
            stimulus_cropped = stimulus
        lines_cropped = line_mat
    if y_offset_pix != 0:
        raise NotImplementedError("Y offset cropping not implemented yet.")

    stim_transitions = []
    for e_idx in df_epochs.index:
        # interval = df_epochs.at[e_idx, 'backgroundFrameDwell']
        interval = df_epochs["epoch_parameters"][e_idx]["backgroundFrameDwell"]
        preFrames = int(np.round(60 * df_epochs.at[e_idx, "preTime"] / 1e3))
        frame_transitions_ls = []
        for i in range(preFrames, lines_cropped.shape[1]):
            if i - preFrames % interval == 0:
                frame_transitions_ls.append(i)
        stim_transitions.append(frame_transitions_ls)

    if b_lines_only:
        d_output = {
            "line_mat": lines_cropped,
            "contrast_mat": contrast_mat,
            "stim_transitions": stim_transitions,
        }
    else:
        d_output = {
            "stim_frames": stimulus_cropped,
            "line_mat": lines_cropped,
            "contrast_mat": contrast_mat,
            "stim_transitions": stim_transitions,
        }
    return d_output


def make_spot_image(ht, wt, center_row, center_col, diam, background, intensity):
    Y, X = np.ogrid[:ht, :wt]
    dist_from_center = np.sqrt((X - center_col) ** 2 + (Y - center_row) ** 2)
    mask = dist_from_center <= diam / 2
    img = np.zeros((ht, wt), dtype=np.float32) + background
    img[mask] = intensity
    # Scale to (-1, 1)
    img = (img - 0.5) * 2
    return img


def make_expanding_spots(
    df_epochs: pd.DataFrame,
    d_display: dict,
    ds_mu: float = 10.0,
):
    # Get display parameters
    d_epoch_params = df_epochs.iloc[0]["epoch_parameters"]
    # Get screen size in (rows, cols)
    screen_size = np.array(d_epoch_params["canvasSize"]).astype(int)[::-1]
    d_display_params = {
        "screen_size": screen_size,
        "mu_per_pix": d_epoch_params["micronsPerPixel"],
        "ds_mu": ds_mu,
    }
    d_display_params["ds_pix"] = int(
        d_display_params["ds_mu"] / d_display_params["mu_per_pix"]
    )
    d_display_params["ds_screen_size"] = (
        d_display_params["screen_size"] / d_display_params["ds_pix"]
    ).astype(int)
    img_size = d_display_params["ds_screen_size"]

    # Generate images for all epochs
    all_images = []
    for e_idx in tqdm.tqdm(df_epochs.index, desc="Generating images"):
        spot_diam_um = get_df_dict_vals(df_epochs, "currentSpotSize")[e_idx]
        spot_diam_ds = int(np.round(spot_diam_um / d_display_params["ds_mu"]))
        # Center offset is in x, y pixels. Get in row, col format.
        center_offset_pix = get_df_dict_vals(df_epochs, "centerOffset")[e_idx][::-1]
        center_offset_ds = (center_offset_pix / d_display_params["ds_pix"]).astype(int)
        center_row = int(np.round(img_size[0] / 2 + center_offset_ds[0]))
        center_col = int(np.round(img_size[1] / 2 + center_offset_ds[1]))

        background = get_df_dict_vals(df_epochs, "backgroundIntensity")[e_idx]
        intensity = get_df_dict_vals(df_epochs, "spotIntensity")[e_idx]

        img = make_spot_image(
            img_size[0],
            img_size[1],
            center_row,
            center_col,
            spot_diam_ds,
            background,
            intensity,
        )
        all_images.append(img)
    all_images = np.array(all_images)

    d_output = {"image_data": all_images, "d_display_params": d_display_params}

    return d_output


def load_doves_img(img_path, shape=(1024, 1536)):
    # Read in the image as ieee-be
    with open(img_path, "rb") as f:
        data = f.read()
    data_f = np.frombuffer(data, dtype="uint16").byteswap()

    img = data_f.reshape(shape)
    img = img.astype(float)
    img = img / img.max()

    # Convert to unsigned 8-bit integer
    # img = img*255
    # img = img.astype(np.uint8)

    return img


def make_single_doves_movie(
    srs_epoch: pd.Series,
    D_DOVES_DATA: dict,
    STR_DOVES_IMG_DIR: str,
    d_display: dict,
    b_ds_to_stix=True,
    stix_dims=(127, 203),
    verbose=False,
):
    # Fetch stimulus params
    n_mag_factor = srs_epoch["epoch_parameters"]["magnificationFactor"]
    n_stim_idx = srs_epoch["epoch_parameters"]["stimulusIndex"]
    n_stim_idx = int(n_stim_idx)
    wait_time_s = srs_epoch["epoch_parameters"]["waitTime"] / 1e3
    duration_s = srs_epoch["epoch_parameters"]["stimTime"] / 1e3
    duration_frames = int(np.round(duration_s * d_display["stage_frame_rate"]))
    wait_frames = int(np.round(wait_time_s * d_display["stage_frame_rate"]))
    if verbose:
        print(f"Movie params: ")
        print(f"    magnificationFactor: {n_mag_factor}")
        print(f"    stimulusIndex: {n_stim_idx} (matlab 1-based index)")
        print(f"    waitTime: {wait_time_s:.2f} s")
        print(f"    stimTime: {duration_s:.2f} s")
        print(f"    wait_frames: {wait_frames}")
        print(f"    total_frames: {duration_frames}")

    n_stim_idx -= 1  # from matlab to python indexing
    img_size = np.array([1024, 1536])
    scene_size = img_size * n_mag_factor
    scene_size = np.round(scene_size).astype(int)
    screen_size = np.array([d_display["n_ht"], d_display["n_wt"]], dtype=int)

    p0 = scene_size / 2
    x_vals = np.arange(-screen_size[1] / 2, screen_size[1] / 2)
    y_vals = np.arange(-screen_size[0] / 2, screen_size[0] / 2)

    idx_imgname = 2
    idx_eyeX = 3
    idx_eyeY = 4
    # idx_frozenX = 7
    # idx_frozenY = 8
    # micronsPerArcmin = 3.3
    xTraj = D_DOVES_DATA["FEMdata"][0, n_stim_idx][idx_eyeX][0]
    yTraj = D_DOVES_DATA["FEMdata"][0, n_stim_idx][idx_eyeY][0]

    timeTraj = np.arange(0, len(xTraj)) / 200

    # Normalize xy trajectories relative to center of image
    xTraj = -(xTraj - img_size[1] / 2)
    yTraj = yTraj - img_size[0] / 2

    # Negate xTraj bc here we are moving screen, protocol moves center of image
    xTraj = -xTraj
    # yTraj stays bc (0,0) is bottom left in display. Positive yTraj moves image up, screen down.

    # Convert from arcmin to pixels. 1 VH pixel = 1 arcmin = 3.3 um on monkey retina.
    xTraj = xTraj * 3.3 / d_display["mu_per_pixel"]
    yTraj = yTraj * 3.3 / d_display["mu_per_pixel"]

    imageName = D_DOVES_DATA["FEMdata"][0, n_stim_idx][idx_imgname][0]
    str_img_path = os.path.join(STR_DOVES_IMG_DIR, imageName)
    if verbose:
        print(f"Loading image {imageName} from {str_img_path}")
    img = load_doves_img(str_img_path, shape=img_size)

    img_mean = np.mean(img)
    # Upscale img to scene_size with nn
    img = cv2.resize(
        img, tuple(scene_size[::-1].astype(int)), interpolation=cv2.INTER_NEAREST
    )

    # Final movie dims
    n_traj_frames = duration_frames - wait_frames
    if not b_ds_to_stix:
        stix_dims = screen_size
    frames = np.zeros((n_traj_frames, stix_dims[0], stix_dims[1]))
    frames = frames + img_mean

    if verbose:
        print(
            f"Creating movie for {imageName} with shape {img.shape} and scene size {scene_size}, fitting in {screen_size}"
        )
    if b_ds_to_stix:
        print(f"And downsampling to stix dims {stix_dims}.")
    ls_px = []
    ls_py = []
    for f_idx in tqdm.trange(n_traj_frames, desc="Generating frames"):
        t = f_idx * 1 / d_display["mean_frame_rate"]
        if t > timeTraj.max():
            t = timeTraj.max()
        dx = np.interp(t, timeTraj, xTraj)
        dy = np.interp(t, timeTraj, yTraj)

        # Update position
        p = p0 + np.array([dy, dx]).squeeze()
        ls_px.append(p[1])
        ls_py.append(p[0])
        x_idx = np.round(p[1] + x_vals).astype(int)
        y_idx = np.round(p[0] + y_vals).astype(int)

        x_good = (x_idx >= 0) & (x_idx < scene_size[1])
        y_good = (y_idx >= 0) & (y_idx < scene_size[0])

        frame = np.zeros(screen_size) + img_mean
        assign_idx = np.ix_(np.where(y_good)[0], np.where(x_good)[0])
        frame[assign_idx] = img[y_idx[y_good], :][:, x_idx[x_good]]

        if b_ds_to_stix:
            frame = cv2.resize(frame, stix_dims[::-1], interpolation=cv2.INTER_AREA)

        frames[f_idx] = frame

    # Add wait frames
    if verbose:
        print(
            f"Adding {wait_frames} wait frames to {frames.shape} for {wait_time_s} s."
        )
    full_frames = np.zeros((duration_frames, frames.shape[1], frames.shape[2]))
    full_frames[:wait_frames] = frames[0]
    full_frames[wait_frames:] = frames
    frames = full_frames
    if verbose:
        print(f"New frames shape: {frames.shape}")

    # Rescale from (0,1) to (-1, 1)
    frames = frames * 2 - 1
    if verbose:
        print(
            f"Movie scaled to (-1, 1) contrast: min {frames.min():.2f}, max {frames.max():.2f}"
        )

    d_out = {
        "frames": frames,  # (frames, rows, cols)
        "image_name": imageName,
        "image": img,  # (1024, 1536) original image, upscaled to scene size by mag factor
        "center_x_pos": ls_px,
        "center_y_pos": ls_py,
    }

    return d_out


def make_all_doves_movies(
    df_epochs: pd.DataFrame,
    d_display: dict,
    str_manookin_pkg_dir,
    b_ds_to_stix=True,
    stix_dims=(127, 203),
    verbose=True,
):
    D_DOVES_DATA = loadmat(
        os.path.join(
            str_manookin_pkg_dir, "resources", "doves", "dovesFEMstims20160826.mat"
        )
    )
    STR_DOVES_IMG_DIR = os.path.join(
        str_manookin_pkg_dir, "resources", "doves", "images"
    )

    d_out = {
        "movies": [],
        "image_names": [],
        "images": [],
        "center_x_pos": [],
        "center_y_pos": [],
    }

    n_epochs = len(df_epochs)
    for i in range(n_epochs):
        print(f"Processing epoch {i + 1}/{n_epochs}")
        d_movie = make_single_doves_movie(
            df_epochs.iloc[i],
            D_DOVES_DATA,
            STR_DOVES_IMG_DIR,
            d_display,
            b_ds_to_stix,
            stix_dims,
            verbose,
        )
        d_out["movies"].append(d_movie["frames"])
        d_out["image_names"].append(d_movie["image_name"])
        d_out["images"].append(d_movie["image"])
        d_out["center_x_pos"].append(d_movie["center_x_pos"])
        d_out["center_y_pos"].append(d_movie["center_y_pos"])

    # If all movie have same frames, can stack into array
    frame_counts = [movie.shape[0] for movie in d_out["movies"]]
    if len(np.unique(frame_counts)) == 1:
        print(
            f"All movies have same frame count of {frame_counts[0]}, stacking into array."
        )
        # (n_epochs, frames, rows, cols)
        d_out["movies"] = np.array(d_out["movies"])
    else:
        print(f"Movies have different frame counts: {frame_counts}, keeping as list.")

    return d_out


def get_df_dict_vals(df, key, col_name="epoch_parameters"):
    vals = np.array([d[key] for d in df[col_name].values])
    return vals


def load_mp4(str_mp4, b_crop_screencap=True, display_dims=(600, 800)):
    cap = cv2.VideoCapture(str_mp4)
    rec_frames = []
    while True:
        ret, rec_frame = cap.read()
        if not ret:
            break
        # Convert BGR frame to RGB
        rec_frame = cv2.cvtColor(rec_frame, cv2.COLOR_BGR2RGB)
        rec_frames.append(rec_frame)
    cap.release()

    rec_frames = np.array(rec_frames)
    print(f"Loaded {len(rec_frames)} frames from {str_mp4}")
    print(f"Frame shape: {rec_frames.shape}")

    if b_crop_screencap:
        n_rows, n_cols = display_dims
        rec_frames = np.array([r_frame[:n_rows, :n_cols, :] for r_frame in rec_frames])
        print(f"Cropped frame shape: {rec_frames.shape}")
    return rec_frames


def _resolve_pattern_mode_framerate(
    d_display: dict,
):
    """Helper function to resolve the true mean frame rate of pattern mode blocks.
    This is necessary because not all pattern mode experiments had their frame times
    interpolated to account for pattern rate, so some have correct frame times and
    others have 59.94Hz frame times.

    Args:
        d_display (dict): display params dictionary contained in a StimBlock object

    Returns:
        float: the mean frame rate after resolving for upsampling
    """

    mean_frame_rate = d_display['mean_frame_rate']

    if mean_frame_rate is None:
        raise ValueError(
            'Mean frame rate is none, cannot resolve pattern mode '
            'frame rate.'
        )

    upsample_rate = d_display['upsample_rate']

    if d_display['mean_frame_rate'] < 65:
        # This experiment's frame times weren't upsampled
        mean_frame_rate = d_display['mean_frame_rate']*upsample_rate

    return mean_frame_rate

def _get_spatial_noise_pre_frames(
    df_epochs: pd.DataFrame,
    d_display: dict,
) -> list:
    """Helper function for determining the right amount of pre_frames
    in a run of spatial noise. Appropriately accounts for pattern mode
    and missing pre-frame.

    Args:
        d_display (dict): Display information dictionary contained in every stim
            and response block.
        df_epochs (DataFrame): df_epochs from MEAStimBlock or MEAResponseBlock

    Returns:
        list: number of pre frames per epoch, one for each epoch, accounting for
            pattern mode interpolation. If all values are same, returns an int.

        NOTE: for now returning a list is redundant... every epoch should have the
            same number of pre_frames. But it is possible to change the pre_time
            per epoch if one so chooses so this function is built with that potential
            future in mind.

        The result is floored at 0. Both branches subtract a constant -- the
        upsample_rate for the state.time route, 1 for the saved pre_frames route --
        and a short enough preTime drives that negative. preTime = 0 is the clear
        case: it gives -upsample_rate. A negative count is not a count, and nothing
        downstream raises on one; it shifts generation_index the wrong way and
        misaligns the stimulus against the spikes silently. The constants themselves
        are NOT the problem and must stay -- they are trigger lag and the skipped
        draw at frame = 0, validated against optometer readings.
    """

    mode = d_display['mode']
    df_epochs = df_epochs.reset_index(drop=True)
    pre_time = [df_epochs.at[i, 'epoch_parameters']['preTime'] for i in df_epochs.index]
    stage_frame_rate = d_display['stage_frame_rate']
    upsample_rate = d_display['upsample_rate']

    # If pre_frames are provided, pull those here
    preset_pre_frames = [df_epochs.at[i, 'epoch_parameters'].get('pre_frames') for i in df_epochs.index]

    # Read per epoch. frameDwell cycles through obj.frameDwells in the protocol,
    # and this function already returns a list per epoch for that reason.
    dwell = [df_epochs.at[i, 'epoch_parameters']['frameDwell'] for i in df_epochs.index]

    # MATLAB's first draw is at state.frame == preF + frameDwell, while the
    # regenerated array puts it at index 0. The conventions differ by frameDwell,
    # which is (frameDwell - 1) relative to the D = 1 case measured at the prep.
    dwell_term = [0 if mode == 'pattern' else int(d) - 1 for d in dwell]

    # If we're in pattern mode, we don't use pre_frames, we use preTime and state.Time
    # Similarly, if it's an older run when pre_frames was None, we use state.time based
    # on stage's assumed frame rate
    if (mode == 'pattern') or any(pf is None for pf in preset_pre_frames):
        # Nominal frame time per stage clock
        nominal_fm_time = 1/stage_frame_rate*1e3

        # Number of preTime frame monitor flips, accounting for the missing pre_frame and for 
        # the fact that we missed as many frames as the upsample rate because the frame monitor
        # flips black to white at 60Hz regardless. 
        state_time_pre_frames = [np.ceil(pre_time[i]/nominal_fm_time).astype(int)-upsample_rate for i in df_epochs.index]

        return [max(int(st)+dwell_term[idx], 0) for idx, st in enumerate(state_time_pre_frames)]

    else:
        return [max(int(pf)-1+dwell_term[idx], 0) for idx, pf in enumerate(preset_pre_frames)]


def _get_spatial_noise_events(
    numXStixels: int,
    numYStixels: int,
    numXChecks: int,
    numYChecks: int,
    gridSizeUm: float,
    chromaticClass: str,
    unique_frames: int,
    repeat_frames: int,
    stepsPerStixel: int,
    seed: int,
    frameDwell: int,
    gaussianFilter: bool = False,
    filterSdStixels: float = 1.0,
    canvasSize: tuple | None = None,
    micronsPerPixel: float | None = None,
    repeating_seed: int | None = None,
    rows: tuple | None = None,
    cols: tuple | None = None,
):
    """
    Get the frame sequence for the SpatialNoise.m. Originally a copy from symphony_data.py
    Heavily edited, refactored, and updated by 09/13/2026. This private helper function
    does most of the work, and the original get_spatial_noise_frames() is a wrapper that calls
    this function and then does the frameDwell expansion on top of it. This saves a massive amount
    of memory for frameDwell > 1 during STA calc, since we don't need to store the full frameDwell 
    expanded version in memory first.

    Args:
        numXStixels: number of stixels in the x direction.
        numYStixels: number of stixels in the y direction.
        numXChecks: number of checks in the x direction.
        numYChecks: number of checks in the y direction.
        chromaticClass: chromatic class of the stimulus.
        numFrames: number of frames in the stimulus.
        stepsPerStixel: number of steps per stixel.
        seed: seed for the random number generator.
        frameDwell: number of frames to dwell on each frame.

    Returns:
        stimulus: 4D array of frames (n_frames, x, y, n_colors) as uint8 array.
        steps: array of jitter steps to apply if stepsPerStixel > 0
    """
    params = locals()
    # Build Spatial Noise Streaming object:
    spatial_noise_stream = SpatialNoiseStimulusStream(**params)

    e_hi = 0
    stimulus = None
    n_total_events = np.floor((unique_frames+repeat_frames)/frameDwell).astype(int)

    while e_hi < n_total_events:
        e_lo, e_hi, chunk_stim = spatial_noise_stream.next_chunk(n_total_events)
        if stimulus is None:
            stimulus = chunk_stim
        else:
            stimulus = np.concatenate([stimulus, chunk_stim], axis = 0)

    return stimulus, spatial_noise_stream.steps

def _resolve_crop_window(
    numXChecks: int,
    numYChecks: int,
    crop_fraction: float | None = None,
    crop_window: dict | None = None,
) -> tuple:

    if crop_window is not None and crop_fraction is not None:
        raise ValueError(
            'Provide crop_window OR crop_fraction, but NOT both'
        )

    # Apply Crop 
    if crop_fraction is not None:
        center_row = int(np.round(numYChecks/2))
        center_col = int(np.round(numXChecks/2))
        n_rows = int(np.round(crop_fraction * numYChecks))
        n_cols = int(np.round(crop_fraction * numXChecks))

        rows = (
            max(0, center_row - int(n_rows/2)),
            min(int(numYChecks), center_row + int(n_rows/2)+1),
        )

        cols = (
            max(0, center_col - int(n_cols/2)),
            min(int(numXChecks), center_col + int(n_cols/2)+1),
        )

    elif crop_window is not None:

        rows = (
            max(0, crop_window['center_row']-int(crop_window['n_rows']/2)),
            min(int(numYChecks), crop_window['center_row']+int(crop_window['n_rows']/2)+1)
        )
        
        cols = (
            max(0,crop_window['center_col']-int(crop_window['n_cols']/2)),
            min(int(numXChecks), crop_window['center_col']+int(crop_window['n_cols']/2)+1),
        )
    else:
        rows = (0, numYChecks)
        cols = (0, numXChecks)

    return rows, cols

def _get_spatial_noise_block_params(
    df_epochs: pd.DataFrame,
    d_display: dict,
    canvas_size: tuple | None = None,
) -> dict:

    # Collect block level params once and reuse
    if canvas_size is None:
        canvas_size = (int(d_display['n_ht']), int(d_display['n_wt']))

    numXChecks = df_epochs.at[df_epochs.index[0], 'epoch_parameters']['numXChecks']
    numYChecks = df_epochs.at[df_epochs.index[0], 'epoch_parameters']['numYChecks']
    
    gridSize = df_epochs.at[df_epochs.index[0], 'epoch_parameters']['gridSize']
    chromaticClass = df_epochs.at[df_epochs.index[0], 'epoch_parameters']['chromaticClass']

    gaussianFilter = df_epochs.at[df_epochs.index[0], 'epoch_parameters'].get("gaussianFilter")

    filterSdStixels = df_epochs.at[df_epochs.index[0], 'epoch_parameters'].get('filterSdStixels')

    micronsPerPixel = d_display['mu_per_pixel']

    repeating_seed = df_epochs.at[df_epochs.index[0], 'epoch_parameters'].get('repeating_seed')


    d_out = {
        'canvas_size': canvas_size,
        'numXChecks': int(numXChecks),
        'numYChecks': int(numYChecks),
        'gridSizeUm': gridSize,
        'chromaticClass': chromaticClass,
        'gaussianFilter': gaussianFilter,
        'filterSdStixels': filterSdStixels,
        'micronsPerPixel': micronsPerPixel,
        'repeating_seed': repeating_seed,
    }

    return d_out


class SpatialNoiseStimulusStream:

    def __init__(
            self, 
            numXStixels: int,
            numYStixels: int,
            numXChecks: int,
            numYChecks: int,
            gridSizeUm: float,
            chromaticClass: str,
            unique_frames: int,
            repeat_frames: int,
            stepsPerStixel: int,
            seed: int,
            frameDwell: int,
            gaussianFilter: bool = False,
            filterSdStixels: float = 1.0,
            canvasSize: tuple | None = None,
            micronsPerPixel: float | None = None,
            repeating_seed: int | None = None,
            rows: tuple | None = None,
            cols: tuple | None = None,
    ):
        self.numXStixels = numXStixels
        self.numYStixels = numYStixels
        self.numXChecks = numXChecks
        self.numYChecks = numYChecks
        self.gridSizeUm = gridSizeUm
        self.chromaticClass = chromaticClass
        self.unique_frames = unique_frames
        self.repeat_frames = repeat_frames
        self.stepsPerStixel = stepsPerStixel
        self.seed = seed
        self.frameDwell = frameDwell
        self.gaussianFilter = gaussianFilter
        self.filterSdStixels = filterSdStixels
        self.canvasSize = canvasSize
        self.micronsPerPixel = micronsPerPixel
        self.repeating_seed = repeating_seed


        # Print input params
        if self.canvasSize is None:
            self.canvasSize = (1140, 1824)
            print(f"canvasSize not provided, defaulting to {self.canvasSize}")
        if self.micronsPerPixel is None:
            self.micronsPerPixel = 3.37
            print(f"micronsPerPixel not provided, defaulting to {self.micronsPerPixel}")
        if self.repeating_seed is None:
            self.repeating_seed = 1
            print(f"repeating_seed not provided, defaulting to {self.repeating_seed}")

        if rows is None:
            self.rows = (0, self.numYChecks)
        else:
            self.rows = rows

        if cols is None:
            self.cols = (0, self.numXChecks)
        else:
            self.cols = cols

        self.n_rows = int(self.rows[1]-self.rows[0])
        self.n_cols = int(self.cols[1]-self.cols[0])

        # Chromatic class determines time factor
        # Eg-2 for BY first generates 2*num_frames, then splits into B and Y frames.
        if self.chromaticClass == "BY":
            self.tfactor = 2
        elif self.chromaticClass == "RGB":
            self.tfactor = 3
        # Black/white checks
        else:
            self.tfactor = 1

        # Get number of unique events:
        self.n_unique_events = np.floor(self.unique_frames/self.frameDwell).astype(int)
        self.n_total_events = np.floor((self.unique_frames+self.repeat_frames)/self.frameDwell).astype(int)

        self.usize = int(self.tfactor*self.n_unique_events)
        self.tsize = int(self.tfactor*self.n_total_events)
        self.rsize = self.tsize-self.usize

        #### ------- Generate the motion trajectory of the larger stixels. ------ ####
        # Seed the number generator.
        np.random.seed(int(self.seed))

        # Compute gridSizePix, stixelSizePix.
        self.gridSizePix = lcr_video_device_um_to_pix(self.gridSizeUm, self.micronsPerPixel)
        self.stixelSizePix = self.gridSizePix * self.stepsPerStixel
        # print(f'Grid size: {gridSizePix} pix, Stixel size: {stixelSizePix} pix')

        # Random steps range from 0-(stepsPerStixel-1), resetting to 'repeating_seed' once we hit repeat frames
        if self.repeat_frames > 0:
            self.steps = np.zeros((self.n_total_events,2))
            # Set unique jitter
            self.steps[:self.n_unique_events] = np.round((self.stepsPerStixel-1)*np.random.rand(self.n_unique_events,2))
            # Reset seed between unique and repeat sections
            np.random.seed(self.repeating_seed)
            # Set repeat jitter
            self.steps[self.n_unique_events:] = np.round((self.stepsPerStixel-1) * np.random.rand(self.n_total_events - self.n_unique_events,2))
        else:
            # If repeat frames == 0, set all frames using unique jitter
            self.steps = np.round((self.stepsPerStixel-1) * np.random.rand(self.n_total_events, 2))

        # Re-Seed the random number generator to prepare for creating chunk stream.
        np.random.seed(int(self.seed))
        self.cursor = 0

    def next_chunk(self, max_events):

        # On the off chance unique_time == 0, we need to assign repeat seed right away.
        if self.cursor == self.n_unique_events:
            np.random.seed(self.repeating_seed)
        
        # Check cursor, set broundary
        if self.cursor < self.n_unique_events:
            next_boundary = self.n_unique_events
        else:
            next_boundary = self.n_total_events

        # Set row boundaries
        e_lo = self.cursor
        e_hi = min(self.cursor + max_events, next_boundary)

        row_lo, row_hi = (e_lo*self.tfactor, e_hi*self.tfactor)
        n_rows_to_draw = int((e_hi-e_lo)*self.tfactor)

        # Set unique sequence
        gridValues = np.random.rand(n_rows_to_draw, int(self.numXStixels * self.numYStixels)).astype(np.float32)

        # Reshape to (t, y, x)
        gridValues = np.reshape(gridValues, (n_rows_to_draw, int(self.numXStixels), int(self.numYStixels)))
        gridValues = np.transpose(gridValues, (0, 2, 1))

        # Binarize to 0 and 1, then convert to contrast (-1 to 1)
        # 'out = gridValues' is slower but it makes this operation 
        # in-place so we don't allocate another array in memory.
        gridValues = np.round(gridValues, out=gridValues)

        # Same concept here, don't allocate another array, do the
        # multiplication and subtraction in place
        gridValues *= 2
        gridValues -= 1

        # Filter the stixels if indicated.
        if self.gaussianFilter:
            for i in range(n_rows_to_draw):
                frame_tmp = gaussian_filter(
                    gridValues[i, :, :], sigma=self.filterSdStixels, order=0, mode="wrap"
                )
                gridValues[i, :, :] = 0.5 * frame_tmp / np.std(frame_tmp)
            gridValues[gridValues > 1.0] = 1.0
            gridValues[gridValues < -1.0] = -1.0

        # Cast to unit8, doing all operations in place to avoid allocating
        # another array in memory.
        gridValues *= 127.5
        gridValues += 127.5
        np.round(gridValues, out=gridValues)
        gridValues = gridValues.astype(np.uint8)

        # frameValues is downscaled version of full canvas, containing the cropped fullGrid.
        frameValues = np.full((n_rows_to_draw, self.n_rows, self.n_cols), 128, dtype=np.uint8)


        fullGrid_Y = self.numYStixels * self.stepsPerStixel
        fullGrid_X = self.numXStixels * self.stepsPerStixel

        # Compute crop amounts so fullGrid is centered on frameValues canvas.
        crop_Y = (fullGrid_Y - self.numYChecks) / 2
        crop_X = (fullGrid_X - self.numXChecks) / 2
        # print(f'Precise Crop X: {crop_X:.2f}, Crop Y: {crop_Y:.2f}')
        crop_Y = np.round(crop_Y).astype(int)
        crop_X = np.round(crop_X).astype(int)
        # print(f'Rounded Crop X: {crop_X}, Crop Y: {crop_Y}')

        # Apply the jittered cropping to get frameValues from fullGrid.
        for k in range(n_rows_to_draw):
            x_offset = self.steps[np.floor((row_lo + k) / self.tfactor).astype(int), 0].astype(int)
            y_offset = self.steps[np.floor((row_lo + k) / self.tfactor).astype(int), 1].astype(int)

            # Y jitter moves up and adds to crop from the top.
            y_offset += crop_Y

            # X jitter moves right, so subtracts from crop from the left.
            x_offset = crop_X - x_offset

            # X start and ends
            grid_x_start = x_offset + self.cols[0]
            grid_x_end = grid_x_start + self.n_cols
            frame_x_start = 0
            frame_x_end = self.n_cols

            # Y start and ends
            grid_y_start = y_offset + self.rows[0]
            grid_y_end = grid_y_start + self.n_rows
            frame_y_start = 0
            frame_y_end = self.n_rows

            # For X, need to check if grid_x_start< 0
            # If so, then get frameValues index for leaving left edge gray.
            if grid_x_start < 0:
                frame_x_start = -grid_x_start
                grid_x_start = 0
                grid_x_end = self.n_cols - frame_x_start

            # For both X and Y, need to check if grid_end > fullGrid
            # If so, then get frameValues index for leaving right/bottom edge gray.
            if grid_y_end > fullGrid_Y:
                n_bottom_gray = grid_y_end - fullGrid_Y
                frame_y_end = self.n_rows - n_bottom_gray
                grid_y_end = fullGrid_Y

            if grid_x_end > fullGrid_X:
                n_right_gray = grid_x_end - fullGrid_X
                frame_x_end = self.n_cols - n_right_gray
                grid_x_end = fullGrid_X

            # Assign the larger grid values to the final display frame values.
            row_ix = np.arange(grid_y_start, grid_y_end) // self.stepsPerStixel
            col_ix = np.arange(grid_x_start, grid_x_end) // self.stepsPerStixel
            frameValues[k, frame_y_start:frame_y_end, frame_x_start:frame_x_end] = gridValues[k][np.ix_(row_ix, col_ix)]


        # Create your output stimulus. (t, y, x, 3 color channels)
        t_downsampled = np.ceil(n_rows_to_draw / self.tfactor).astype(int)
        stimulus = np.full((t_downsampled, self.n_rows, self.n_cols, 3), 128, dtype=np.uint8)

        # Get the pixel values into the proper color channels
        if self.chromaticClass == "BY":
            stimulus[:, :, :, 0] = frameValues[0::2, :, :]
            stimulus[:, :, :, 1] = frameValues[0::2, :, :]
            stimulus[:, :, :, 2] = frameValues[1::2, :, :]
        elif self.chromaticClass == "RGB":
            stimulus[:, :, :, 0] = frameValues[0::3, :, :]
            stimulus[:, :, :, 1] = frameValues[1::3, :, :]
            stimulus[:, :, :, 2] = frameValues[2::3, :, :]
        else:  # Black/white checks
            stimulus[:, :, :, 0] = frameValues
            stimulus[:, :, :, 1] = frameValues
            stimulus[:, :, :, 2] = frameValues

        # Set cursor to e_hi and reseed if cursor is at the boundary between n_unique and n_repeat
        self.cursor = e_hi

        return e_lo, e_hi, stimulus


def _build_spatial_noise_epoch_dict(
    epoch_params: dict,
    block_params: dict,
    unique_frames: int,
    repeat_frames: int,
    rows: int,
    cols: int,
) -> dict:
    d_meta = {
        "numXStixels": int(epoch_params['numXStixels']),
        "numYStixels": int(epoch_params['numYStixels']),
        "numXChecks": block_params['numXChecks'],
        "numYChecks": block_params['numYChecks'],
        "gridSizeUm": block_params['gridSizeUm'],
        "chromaticClass": block_params['chromaticClass'],
        "canvasSize": block_params['canvas_size'],
        "unique_frames": int(unique_frames),
        "repeat_frames": int(repeat_frames),
        "stepsPerStixel": int(epoch_params["stepsPerStixel"]),
        "seed": int(epoch_params["seed"]),
        "frameDwell": int(epoch_params["frameDwell"]),
        "rows" : rows,
        "cols" : cols,
    }

    # Add optional arguments that may or may not exist
    if block_params['gaussianFilter'] is not None:
        d_meta["gaussianFilter"] = block_params['gaussianFilter']
    if block_params['filterSdStixels'] is not None:
        d_meta["filterSdStixels"] = block_params['filterSdStixels']
    if block_params['micronsPerPixel'] is not None:
        d_meta["micronsPerPixel"] = block_params['micronsPerPixel']
    if block_params['repeating_seed'] is not None:
        d_meta["repeating_seed"] = int(block_params['repeating_seed'])

    return d_meta

def _prepare_streaming_block(
    df_epochs: pd.DataFrame,
    d_display: dict,
    chunk_size: float,
    crop_fraction: float | None,
    crop_window: dict | None,
) -> dict:

    ls_unique_frames, ls_repeat_frames = get_n_frames_spatial_noise(
        df_epochs=df_epochs,
        d_display=d_display,
    )

    frame_sequence, _ = get_spatial_noise_frame_sequence(
        df_epochs=df_epochs,
        d_display=d_display,
    )

    pre_frames = _get_spatial_noise_pre_frames(
        df_epochs=df_epochs,
        d_display=d_display,
    )

    block_params = _get_spatial_noise_block_params(
        df_epochs=df_epochs,
        d_display=d_display,
    )

    rows, cols = _resolve_crop_window(
        numXChecks=block_params['numXChecks'],
        numYChecks=block_params['numYChecks'],
        crop_fraction = crop_fraction,
        crop_window=crop_window,
    )

    n_rows = int(rows[1]-rows[0])
    n_cols = int(cols[1]-cols[0])
    chunk_bytes = chunk_size*1e9 # convert from Gb to bytes
    slots_per_chunk = chunk_bytes / (n_rows*n_cols*3)

    d_out = {
        'ls_unique_frames' : ls_unique_frames,
        'ls_repeat_frames' : ls_repeat_frames,
        'frame_sequence' : frame_sequence,
        'pre_frames': pre_frames,
        'block_params': block_params,
        'rows': rows,
        'cols': cols,
        'slots_per_chunk': slots_per_chunk,
    }
    
    return d_out
