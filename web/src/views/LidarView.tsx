// LiDAR sweep nearest to t, seen from above in the vehicle frame (forward = up), coloured by height.
import { useEffect, useRef, useState } from "react";
import { api, type Lidar } from "../api";

const SIZE = 480;

function heightColor(z: number): string {
  // ground (~0 m) grey-blue -> 1 m green -> 2.5 m+ yellow
  const k = Math.max(0, Math.min(1, (z + 0.3) / 2.8));
  const r = Math.round(70 + 185 * k);
  const g = Math.round(110 + 120 * Math.min(1, k * 1.6));
  const b = Math.round(150 - 120 * k);
  return `rgb(${r},${g},${b})`;
}

export function LidarView({ clip, t }: { clip: string; t: number }) {
  const [data, setData] = useState<Lidar | null>(null);
  const [error, setError] = useState<string | null>(null);
  const canvas = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    let alive = true;
    const timer = setTimeout(() => {
      api
        .lidar(clip, t)
        .then((d) => alive && setData(d))
        .catch((e: Error) => alive && setError(e.message));
    }, 120); // wait until the cursor stops moving
    return () => {
      alive = false;
      clearTimeout(timer);
    };
  }, [clip, t]);

  useEffect(() => {
    const c = canvas.current;
    if (!c || !data?.available) return;
    const ctx = c.getContext("2d")!;
    const r = data.radius_m;
    const s = SIZE / (2 * r);
    ctx.fillStyle = "#1d2124";
    ctx.fillRect(0, 0, SIZE, SIZE);
    ctx.strokeStyle = "rgba(255,255,255,0.12)";
    for (let m = 10; m <= r; m += 10) {
      ctx.beginPath();
      ctx.arc(SIZE / 2, SIZE / 2, m * s, 0, Math.PI * 2);
      ctx.stroke();
    }
    for (const [x, y, z] of data.points) {
      ctx.fillStyle = heightColor(z);
      ctx.fillRect(SIZE / 2 - y * s, SIZE / 2 - x * s, 1.4, 1.4);
    }
    ctx.fillStyle = "#E5B21A"; // ego car, ~4.5 x 1.9 m
    ctx.fillRect(SIZE / 2 - 0.95 * s, SIZE / 2 - 3.6 * s, 1.9 * s, 4.6 * s);
  }, [data]);

  if (error) return <p className="err">LiDAR: {error}</p>;
  if (data && !data.available) return <p className="muted">Clip này không có LiDAR.</p>;
  return (
    <figure className="lidar">
      <canvas ref={canvas} width={SIZE} height={SIZE} aria-label="LiDAR nhìn từ trên" />
      <figcaption>
        {data ? (
          <>
            LIDAR_TOP lúc {data.t.toFixed(2)} s ({data.n_sweeps} lần quét, 10 Hz), {data.points.length.toLocaleString()} điểm trong {data.radius_m} m;
            vòng tròn cách 10 m; màu theo độ cao (xám mặt đường → vàng cao)
          </>
        ) : (
          "Đang tải LiDAR..."
        )}
      </figcaption>
    </figure>
  );
}
