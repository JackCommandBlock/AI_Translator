"""Map OpenCV FFmpeg's limited-range BT.601 decode to tagged BT.709."""
import logging
import subprocess


def to_709(rgb):
    r, g, b = rgb
    y = .299*r + .587*g + .114*b
    cb, cr = (b-y)/1.772, (r-y)/1.402
    return [min(255, max(0, round(x))) for x in
            (y+1.5748*cr, y-.187324*cb-.468124*cr, y+1.8556*cb)]


def calibrate(cfg, observations):
    if not observations:
        return
    try:
        meta = subprocess.check_output([cfg.ffprobe_bin, "-v", "error", "-select_streams", "v:0",
                                        "-show_entries", "stream=color_space,color_range",
                                        "-of", "csv=p=0", str(cfg.video_path)], text=True)
    except (OSError, subprocess.CalledProcessError):
        logging.getLogger("pipeline").warning("无法确认视频色彩矩阵，保留解码色")
        return
    tags = set(meta.strip().split(","))
    if "bt709" in tags and "pc" not in tags:
        for o in observations:
            c = o["color"]
            for key in ("rgb", "fill", "outline"):
                if c.get(key):
                    c[key] = to_709(c[key])
