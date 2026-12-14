"""Prompt text for floor-points episodes. The image is passed separately (one image per prompt)."""

from __future__ import annotations

FRAME_TEXT = {
    "image_up": ("Floor coordinate frame (metres): the origin is the point on the floor directly below the camera; "
                 "+X points along the floor in the direction that appears as 'up' (towards the top edge) in the image; "
                 "+Y points along the floor to the left of +X (towards the left edge of the image)."),
    "forward": ("Floor coordinate frame (metres): the origin is the point on the floor directly below the camera; "
                "+X is the camera's viewing direction projected onto the floor; +Y points to the left of +X."),
}
POSE_TEXT = {
    "image_up": ("tilt_deg: angle (degrees) by which the optical axis is tilted away from straight down towards +X "
                 "(positive = the camera looks towards the top of the image, negative = towards the bottom); "
                 "roll_deg: angle (degrees) by which the optical axis is tilted towards +Y "
                 "(positive = towards the left of the image). A camera pointing straight down has tilt 0 and roll 0."),
    "forward": ("tilt_deg: angle (degrees, >= 0) between the optical axis and straight down; "
                "roll_deg: rotation (degrees) of the image about the optical axis, 0 when the image's up direction "
                "lies in the vertical plane containing the viewing direction, positive = counter-clockwise image rotation."),
}


def build_prompt(ep: dict, mode: str) -> str:
    W, H = ep["image_size"]
    head = (f"The image is a {W}x{H} perspective (pinhole, undistorted) photo of a flat warehouse floor, taken by a camera "
            f"mounted {ep['camera_height']:.2f} m above the floor. Horizontal field of view: {ep['hfov_deg']:.0f} degrees; "
            f"square pixels; the principal point is the image centre. {FRAME_TEXT[ep['frame']]} "
            f"Four yellow numbered discs (1-4) mark points on the floor; each point is the centre of its disc.")
    if mode == "points":
        task = ("Estimate the floor coordinates of the four marked points. Answer with a JSON object exactly of the form "
                '{"points": [{"id": 1, "x": X1, "y": Y1}, {"id": 2, "x": X2, "y": Y2}, '
                '{"id": 3, "x": X3, "y": Y3}, {"id": 4, "x": X4, "y": Y4}]} with x, y in metres.')
    elif mode == "pose":
        task = (f"Estimate the camera orientation. {POSE_TEXT[ep['frame']]} Answer with a JSON object exactly of the form "
                '{"tilt_deg": T, "roll_deg": R}.')
    else:
        raise ValueError(mode)
    tail = " You may reason first inside <think>...</think>; the last JSON object in your answer is graded."
    return head + " " + task + tail


def build_multi_prompt(ep: dict, mode: str) -> str:
    """Prompt for a multi-image floor-map episode; the images are passed in order 1..n."""
    n = len(ep["images"])
    W, H = ep["image_size"]
    heights = "; ".join(f"image {im['image']}: {im['camera_height']:.2f} m" for im in ep["images"])
    head = (f"You are given {n} perspective (pinhole, undistorted) photos, in order image 1 to image {n}, of the same "
            f"flat warehouse floor, taken by {n} different ceiling cameras. Each photo is {W}x{H}, horizontal field "
            f"of view {ep['hfov_deg']:.0f} degrees, square pixels, principal point at the image centre. Camera heights "
            f"above the floor: {heights}. The photos overlap: together they form one floor map. "
            f"Shared floor coordinate frame (metres), defined by image 1: the origin is the floor point directly below "
            f"camera 1; +X points along the floor in the direction that appears as 'up' (towards the top edge) in image 1; "
            f"+Y points to the left of +X (towards the left edge of image 1). In every image, four yellow numbered "
            f"discs (1-4) mark floor points; each point is the centre of its disc (numbers restart in each image).")
    if mode == "points":
        task = ("Give the coordinates of every marked point in the SHARED frame. Answer with a JSON object of the form "
                '{"images": [{"image": 1, "points": [{"id": 1, "x": X, "y": Y}, {"id": 2, ...}, {"id": 3, ...}, '
                '{"id": 4, ...}]}, {"image": 2, "points": [...]}, ...]} with one entry per image, x and y in metres.')
    elif mode == "pose":
        task = ("Give each camera's pose. For every image: tilt_deg = angle (degrees) by which its optical axis is tilted "
                "from straight down towards the top of that image, roll_deg = tilt towards the left of that image. For "
                "images 2 and later also: x, y = position (metres, shared frame) of the floor point directly below that "
                "camera, and yaw_deg = direction (degrees, counter-clockwise from shared +X) of the floor direction that "
                "appears as 'up' in that image. Answer with a JSON object of the form "
                '{"images": [{"image": 1, "tilt_deg": T, "roll_deg": R}, '
                '{"image": 2, "x": X, "y": Y, "yaw_deg": A, "tilt_deg": T, "roll_deg": R}, ...]} with one entry per image.')
    else:
        raise ValueError(mode)
    return head + " " + task + " You may reason first inside <think>...</think>; the last JSON object in your answer is graded."
