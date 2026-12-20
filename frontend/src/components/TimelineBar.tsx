import { TICK_MINUTES, fmtTime } from "../lib/normalizers";

interface TimelineBarProps {
  tick: number;
  totalTicks: number;
  frameIndex: number;
  maxFrameIndex: number;
  playing: boolean;
  speedMs: number;
  hint: string;
  onTogglePlay: () => void;
  onScrub: (index: number) => void;
  onSpeedChange: (ms: number) => void;
}

export function TimelineBar({
  tick,
  totalTicks,
  frameIndex,
  maxFrameIndex,
  playing,
  speedMs,
  hint,
  onTogglePlay,
  onScrub,
  onSpeedChange,
}: TimelineBarProps) {
  return (
    <>
      <div className="panel-header panel-header-sub">
        <h2>Simulation Timeline</h2>
        <span className="panel-sub">
          Tick {tick} / {totalTicks}
        </span>
      </div>
      <div className="panel-body">
        <div className="playback-bar">
          <button
            className="btn"
            type="button"
            aria-pressed={playing}
            onClick={onTogglePlay}
          >
            {playing ? "Pause" : "Play"}
          </button>
          <input
            type="range"
            min={0}
            max={maxFrameIndex}
            value={frameIndex}
            step={1}
            aria-label="Simulation timeline"
            onChange={(e) => onScrub(parseInt(e.target.value, 10) || 0)}
          />
          <div className="playback-readout">
            <span>{fmtTime(tick * TICK_MINUTES)}</span>{" "}
            <span className="muted-inline">(10 min/tick)</span>
          </div>
        </div>
        <label className="field field-inline">
          <span>Playback speed</span>
          <select
            value={speedMs}
            onChange={(e) => onSpeedChange(parseInt(e.target.value, 10) || 800)}
          >
            <option value={1200}>0.5×</option>
            <option value={800}>1×</option>
            <option value={400}>2×</option>
            <option value={200}>4×</option>
          </select>
        </label>
        <p className="hint">{hint}</p>
      </div>
    </>
  );
}
