import re
import numpy as np
from scipy.spatial.distance import cdist
from .config import MIN_1S_PER_EVENT, CLEAN_MAX_MISSED_FRAMES, MIN_SURROUNDING_ZEROS


class FlashEvent:
    def __init__(self, row_dict):
        self.rawData          = [row_dict]
        self.last_x           = row_dict['x']
        self.last_y           = row_dict['y']
        self.last_t           = row_dict['t']
        self.cleaned_sequence = None  # set by filter_and_clean_events

    def add_detection(self, row_dict):
        self.rawData.append(row_dict)
        self.last_x = row_dict['x']
        self.last_y = row_dict['y']
        self.last_t = row_dict['t']

    @property
    def startTime(self):
        return self.rawData[0]['t']

    @property
    def duration(self):
        """Duration in frames (end frame - start frame)."""
        return self.rawData[-1]['t'] - self.rawData[0]['t']

    @property
    def mean_x(self):
        return np.mean([r['x'] for r in self.rawData])

    @property
    def mean_y(self):
        return np.mean([r['y'] for r in self.rawData])

    @property
    def sequence(self):
        """Binary string: '1' for frames with a detection, '0' for gaps."""
        if not self.rawData:
            return ""
        time_set = {r['t'] for r in self.rawData}
        min_t = min(time_set)
        max_t = max(time_set)
        return "".join('1' if t in time_set else '0'
                       for t in range(int(min_t), int(max_t) + 1))


def extract_flash_events(df, max_dist=0.5, max_missed_frames=2):
    """
    Cluster per-frame detections into continuous flash events using greedy
    nearest-neighbour matching each frame.
    """
    df = df.sort_values('t')
    active_events    = []
    completed_events = []

    for t_current, frame_data in df.groupby('t'):
        detections = frame_data.to_dict('records')

        if not active_events:
            active_events = [FlashEvent(d) for d in detections]
            continue

        active_coords = np.array([[e.last_x, e.last_y] for e in active_events])
        det_coords    = np.array([[d['x'],    d['y']]   for d in detections])
        dist_matrix   = cdist(active_coords, det_coords)

        matched_det   = set()
        matched_event = set()

        while True:
            if dist_matrix.size == 0 or np.all(np.isinf(dist_matrix)):
                break
            e_idx, d_idx = np.unravel_index(np.argmin(dist_matrix), dist_matrix.shape)
            time_gap = t_current - active_events[e_idx].last_t

            if dist_matrix[e_idx, d_idx] <= max_dist and time_gap <= (max_missed_frames + 1):
                active_events[e_idx].add_detection(detections[d_idx])
                matched_det.add(d_idx)
                matched_event.add(e_idx)
                dist_matrix[e_idx, :] = np.inf
                dist_matrix[:, d_idx] = np.inf
            else:
                break

        for d_idx, det in enumerate(detections):
            if d_idx not in matched_det:
                active_events.append(FlashEvent(det))

        still_active = []
        for e in active_events:
            if (t_current - e.last_t) > (max_missed_frames + 1):
                completed_events.append(e)
            else:
                still_active.append(e)
        active_events = still_active

    completed_events.extend(active_events)
    return completed_events


def extract_flash_events_from_xyztkj(df):
    """
    Build one FlashEvent per unique trajectory ID ('j' column).
    Each event captures the full multi-blink sequence of one firefly.
    Requires df to have columns ['x', 'y', 't', 'j'].
    """
    events = []
    df_sorted = df.sort_values(by=['j', 't'])
    for _, group in df_sorted.groupby('j'):
        event = None
        for _, row in group.iterrows():
            row_dict = row.to_dict()
            if event is None:
                event = FlashEvent(row_dict)
            else:
                event.add_detection(row_dict)
        if event is not None:
            events.append(event)
    return events


def filter_and_clean_events(events,
                             min_1s=MIN_1S_PER_EVENT,
                             max_missed_frames=CLEAN_MAX_MISSED_FRAMES,
                             min_surrounding_0s=MIN_SURROUNDING_ZEROS):
    """
    Fill short within-event gaps and remove isolated detections, then attach
    the resulting binary string as event.cleaned_sequence.

    Parameters
    ----------
    events            : list of FlashEvent (from extract_flash_events)
    min_1s            : minimum number of '1's required to keep an event
    max_missed_frames : gaps <= this many frames between 1s are filled in
    min_surrounding_0s: isolated 1s surrounded by >= this many 0s are removed

    Returns
    -------
    list of FlashEvent with cleaned_sequence set
    """
    valid_events = []
    for event in events:
        seq = event.sequence
        if seq.count('1') <= min_1s:
            continue

        pattern_fill = rf'(?<=1)0{{1,{max_missed_frames}}}(?=1)'
        seq = re.sub(pattern_fill, lambda m: '1' * len(m.group(0)), seq)

        pattern_noise = rf'(?<=0{{{min_surrounding_0s}}})1(?=0{{{min_surrounding_0s}}})'
        seq = re.sub(pattern_noise, '0', seq)

        if seq.count('1') <= min_1s:
            continue

        event.cleaned_sequence = seq
        valid_events.append(event)

    return valid_events


def build_ideal_counts(events_in_cell, t_window_start, n_frames):
    """
    Build a frame-resolution active-event count array using each event's
    cleaned_sequence (binary pattern) rather than a solid block.
    """
    ideal_counts = np.zeros(n_frames, dtype=int)
    for e in events_in_cell:
        seq_array = np.array(list(e.cleaned_sequence), dtype=int)
        start = int(e.startTime) - t_window_start
        end   = start + len(seq_array)
        s     = max(0, start)
        e_end = min(n_frames, end)
        if s < e_end:
            ideal_counts[s:e_end] += seq_array[s - start : e_end - start]
    return ideal_counts
