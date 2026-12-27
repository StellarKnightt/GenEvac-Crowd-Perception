import React, { useRef, useState } from "react";
import { RotateCcw, Square, Triangle } from "lucide-react";
import { Button } from "@/components/ui/primitives";
import type { RoiType, VideoMetadata } from "@/types/api";

interface Props {
  video: VideoMetadata;
  roiType: RoiType;
  coordinates: number[][];
  onChangeCoordinates: (coords: number[][]) => void;
  previewFrameIndex?: number;
}

export function RoiSelectorCanvas({
  video,
  roiType,
  coordinates,
  onChangeCoordinates,
  previewFrameIndex = 0,
}: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [dragStart, setDragStart] = useState<[number, number] | null>(null);

  const toVideoCoords = (e: React.MouseEvent<SVGSVGElement>): [number, number] => {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = Math.max(0, Math.min(video.width, ((e.clientX - rect.left) / rect.width) * video.width));
    const y = Math.max(0, Math.min(video.height, ((e.clientY - rect.top) / rect.height) * video.height));
    return [Math.round(x), Math.round(y)];
  };

  const handleMouseDown = (e: React.MouseEvent<SVGSVGElement>) => {
    if (roiType === "rectangle") {
      const pt = toVideoCoords(e);
      setDragStart(pt);
      onChangeCoordinates([pt, pt]);
    } else if (roiType === "polygon") {
      const pt = toVideoCoords(e);
      onChangeCoordinates([...coordinates, pt]);
    }
  };

  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    if (roiType === "rectangle" && dragStart) {
      const pt = toVideoCoords(e);
      const x1 = Math.min(dragStart[0], pt[0]);
      const y1 = Math.min(dragStart[1], pt[1]);
      const x2 = Math.max(dragStart[0], pt[0]);
      const y2 = Math.max(dragStart[1], pt[1]);
      onChangeCoordinates([
        [x1, y1],
        [x2, y1],
        [x2, y2],
        [x1, y2],
      ]);
    }
  };

  const handleMouseUp = () => {
    if (dragStart) setDragStart(null);
  };

  const polyPoints = coordinates.map((p) => `${p[0]},${p[1]}`).join(" ");

  return (
    <div className="space-y-2">
      <div
        ref={containerRef}
        className="relative overflow-hidden rounded-lg border border-slate-700 bg-black"
        style={{ aspectRatio: `${video.width} / ${video.height}` }}
      >
        <img
          src={`/api/videos/${video.video_id}/preview?frame=${previewFrameIndex}`}
          alt="ROI Preview"
          className="h-full w-full select-none object-contain"
          draggable={false}
        />
        <svg
          viewBox={`0 0 ${video.width} ${video.height}`}
          className="absolute inset-0 h-full w-full cursor-crosshair"
          onMouseDown={handleMouseDown}
          onMouseMove={handleMouseMove}
          onMouseUp={handleMouseUp}
        >
          {roiType !== "full_frame" && coordinates.length >= 3 && (
            <polygon
              points={polyPoints}
              fill="rgba(59, 130, 246, 0.20)"
              stroke="#3b82f6"
              strokeWidth={3}
            />
          )}
          {roiType === "polygon" &&
            coordinates.map((pt, i) => (
              <circle key={i} cx={pt[0]} cy={pt[1]} r={5} fill="#60a5fa" stroke="#0f172a" strokeWidth={1.5} />
            ))}
        </svg>
      </div>
      <div className="flex items-center justify-between text-xs text-slate-400">
        <div className="flex items-center gap-2">
          {roiType === "rectangle" && (
            <span className="inline-flex items-center gap-1">
              <Square className="h-3.5 w-3.5 text-blue-400" /> Drag on the preview to draw a rectangle ROI.
            </span>
          )}
          {roiType === "polygon" && (
            <span className="inline-flex items-center gap-1">
              <Triangle className="h-3.5 w-3.5 text-blue-400" /> Click vertices on the preview ({coordinates.length} pts).
            </span>
          )}
          {roiType === "full_frame" && <span>Full-frame assessment ({video.width}×{video.height}px).</span>}
          {roiType === "phase6_approved" && <span>Using frozen Phase 6 ROI v1.0 polygon.</span>}
        </div>
        {(roiType === "rectangle" || roiType === "polygon") && coordinates.length > 0 && (
          <Button type="button" variant="ghost" size="sm" onClick={() => onChangeCoordinates([])}>
            <RotateCcw className="h-3.5 w-3.5" /> Clear
          </Button>
        )}
      </div>
    </div>
  );
}

