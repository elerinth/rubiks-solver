import json
import os

import cv2
import numpy as np

# twophase resolves its table folder relative to the process working directory.
# Anchor the process to this repository so premade tables in ./twophase are used
# regardless of where the script is launched.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)

import twophase.solver as sv

# Configuration and display settings
CONFIG_FILE = "settings.json"
MAX_DISPLAY_WIDTH = 1280
MAX_DISPLAY_HEIGHT = 720

DEFAULT_CONFIG = {
    "camera": {"device_index": 0},
    "colors": {
        "W": [230, 128, 128],
        "Y": [190, 135, 175],
        "O": [135, 160, 170],
        "R": [110, 185, 150],
        "B": [100, 135, 80],
        "G": [120, 95, 145],
    },
}


def load_config():
    if not os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, "w") as f:
            json.dump(DEFAULT_CONFIG, f, indent=4)
        return DEFAULT_CONFIG.copy()
    try:
        with open(CONFIG_FILE, "r") as f:
            cfg = json.load(f)
            if "colors" not in cfg:
                cfg["colors"] = DEFAULT_CONFIG["colors"]
            return cfg
    except (json.JSONDecodeError, IOError):
        return DEFAULT_CONFIG.copy()


def save_config(config_data):
    with open(CONFIG_FILE, "w") as f:
        json.dump(config_data, f, indent=4)
    print(f"[INFO] Settings & LAB references saved to {CONFIG_FILE}")


app_config = load_config()

STICKER_BGR = {
    "W": (245, 245, 245),
    "Y": (30, 220, 240),
    "R": (40, 40, 230),
    "O": (20, 130, 250),
    "B": (220, 90, 20),
    "G": (50, 200, 50),
    "?": (80, 80, 80),
}


def get_move_description(move):
    if not move:
        return "Complete"
    move = move.strip().replace("3", "'")
    face_names = {
        "U": "Top Face (White)",
        "D": "Bottom Face (Yellow)",
        "F": "Front Face (Green)",
        "B": "Back Face (Blue)",
        "R": "Right Face (Red)",
        "L": "Left Face (Orange)",
    }
    face = move[0] if move else ""
    if face not in face_names:
        return f"Execute Move: {move}"
    if move.endswith("2"):
        direction = "Turn 180° (Half Turn)"
    elif move.endswith("'"):
        direction = "Turn Counter-Clockwise (90°)"
    else:
        direction = "Turn Clockwise (90°)"
    return f"{face_names[face]}  ->  {direction}"


def normalize_move(move):
    return str(move).strip().replace("3", "'")


def get_color_name(lab_pixel, color_references):
    lightness, a_channel, b_channel = lab_pixel
    if (
        lightness > 215
        and abs(int(a_channel) - 128) < 10
        and abs(int(b_channel) - 128) < 10
    ):
        return "W"
    if lightness < 30:
        return "?"

    best_match = "?"
    min_distance = float("inf")

    for color_key, ref_lab in color_references.items():
        ref_lightness, ref_a, ref_b = ref_lab
        distance = np.sqrt(
            0.8 * (lightness - ref_lightness) ** 2
            + 1.5 * (a_channel - ref_a) ** 2
            + 1.5 * (b_channel - ref_b) ** 2
        )
        if distance < min_distance:
            min_distance = distance
            best_match = color_key

    if min_distance > 75:
        return "?"

    return best_match


def draw_glass_panel(frame, x1, y1, x2, y2, alpha=0.65, color=(25, 25, 30)):
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (90, 95, 110), 1)


def draw_move_arrow(frame, move, start_x, start_y, box_size):
    cell = box_size // 3
    mid = box_size // 2
    arrow_color = (0, 230, 255)
    thickness = 5

    left_col = start_x + cell // 2
    right_col = start_x + box_size - cell // 2
    top_row = start_y + cell // 2
    bot_row = start_y + box_size - cell // 2

    def draw_arrow(start, end):
        cv2.arrowedLine(
            frame,
            start,
            end,
            arrow_color,
            thickness,
            tipLength=0.25,
        )

    def draw_face_turn(start_angle, end_angle, direction, label_offset):
        center = (start_x + mid, start_y + mid)
        cv2.ellipse(
            frame,
            center,
            (80, 80),
            0,
            start_angle,
            end_angle,
            arrow_color,
            thickness,
        )
        cv2.putText(
            frame,
            direction,
            (center[0] - label_offset, center[1] + 10),
            cv2.FONT_HERSHEY_DUPLEX,
            0.8,
            arrow_color,
            2,
        )

    move = move.replace("3", "'")
    if move.endswith("2"):
        cv2.putText(
            frame,
            "180",
            (
                start_x + box_size // 2 - 30,
                start_y + box_size // 2 + 8,
            ),
            cv2.FONT_HERSHEY_DUPLEX,
            0.9,
            (0, 230, 255),
            2,
        )

    if move in ["R", "R2"]:
        draw_arrow(
            (right_col, start_y + box_size - 25),
            (right_col, start_y + 25),
        )
    elif move == "R'":
        draw_arrow(
            (right_col, start_y + 25),
            (right_col, start_y + box_size - 25),
        )
    elif move in ["L", "L2"]:
        draw_arrow(
            (left_col, start_y + 25),
            (left_col, start_y + box_size - 25),
        )
    elif move == "L'":
        draw_arrow(
            (left_col, start_y + box_size - 25),
            (left_col, start_y + 25),
        )
    elif move in ["U", "U2"]:
        draw_arrow(
            (start_x + box_size - 25, top_row),
            (start_x + 25, top_row),
        )
    elif move == "U'":
        draw_arrow(
            (start_x + 25, top_row),
            (start_x + box_size - 25, top_row),
        )
    elif move in ["D", "D2"]:
        draw_arrow(
            (start_x + 25, bot_row),
            (start_x + box_size - 25, bot_row),
        )
    elif move == "D'":
        draw_arrow(
            (start_x + box_size - 25, bot_row),
            (start_x + 25, bot_row),
        )
    elif move in ["F", "F2"]:
        draw_face_turn(180, 340, "CW", 22)
    elif move == "F'":
        draw_face_turn(200, 360, "CCW", 28)
    elif move.startswith("B"):
        if move.endswith("'"):
            draw_face_turn(200, 360, "CCW", 28)
        else:
            draw_face_turn(20, 180, "CW", 22)


# Cube state and 3D rendering
class RubiksCube3D:
    def __init__(self):
        self.faces = {
            "U": ["W"] * 9,
            "R": ["R"] * 9,
            "F": ["G"] * 9,
            "D": ["Y"] * 9,
            "L": ["O"] * 9,
            "B": ["B"] * 9,
        }
        self.animating = False
        self.anim_face = None
        self.anim_clockwise = True
        self.anim_progress = 1.0
        self.anim_speed = 0.20
        self.anim_quarter_turns = 1

    def set_scanned_faces(self, captured_faces):
        face_order = ("U", "R", "F", "D", "L", "B")
        for face in face_order:
            if face in captured_faces:
                self.faces[face] = list(captured_faces[face])

    def start_animation(self, move):
        move = move.strip().replace("3", "'")
        face = move[0]
        clockwise = not move.endswith("'")
        self.anim_quarter_turns = 2 if move.endswith("2") else 1
        self.animating = True
        self.anim_face = face
        self.anim_clockwise = clockwise
        self.anim_progress = 0.0

    def update_animation(self):
        if not self.animating:
            return

        self.anim_progress += self.anim_speed
        if self.anim_progress >= 1.0:
            self.anim_progress = 1.0
            self.animating = False
            for _ in range(self.anim_quarter_turns):
                self._apply_move_matrix(self.anim_face, self.anim_clockwise)

    def _apply_move_matrix(self, face, clockwise):
        """
        Apply a face turn using 3D sticker coordinates.

        Face arrays are row-major as displayed by render():
          U: viewed from above, front edge is the bottom row
          D: viewed from below, front edge is the top row
          F/B/L/R: viewed straight at that face

        A clockwise turn is -90 degrees around the outward face normal.
        Using position + normal avoids fragile hand-written strip swaps.
        """
        # Each entry maps (face, sticker index) to its cubie position
        # and outward normal in the renderer's x/y/z coordinate system.
        def sticker_geometry(face_name, index):
            row, col = divmod(index, 3)

            if face_name == "U":
                return (col - 1, 1, row - 1), (0, 1, 0)
            if face_name == "D":
                return (col - 1, -1, 1 - row), (0, -1, 0)
            if face_name == "F":
                return (col - 1, 1 - row, 1), (0, 0, 1)
            if face_name == "B":
                return (1 - col, 1 - row, -1), (0, 0, -1)
            if face_name == "L":
                return (-1, 1 - row, col - 1), (-1, 0, 0)
            if face_name == "R":
                return (1, 1 - row, 1 - col), (1, 0, 0)
            raise ValueError(f"Unknown face: {face_name}")

        # Build the inverse lookup so each rotated sticker lands in
        # the correct face and row/column.
        geometry_to_slot = {}
        for face_name in ("U", "R", "F", "D", "L", "B"):
            for index in range(9):
                position, normal = sticker_geometry(face_name, index)
                geometry_to_slot[(position, normal)] = (face_name, index)

        axis = {
            "R": 0,
            "L": 0,
            "U": 1,
            "D": 1,
            "F": 2,
            "B": 2,
        }[face]
        outward_sign = {
            "R": 1,
            "L": -1,
            "U": 1,
            "D": -1,
            "F": 1,
            "B": -1,
        }[face]

        # Clockwise as viewed from outside the selected face.
        quarter_turn = -1 if clockwise else 1
        angle_sign = quarter_turn * outward_sign

        def rotate_vector(vector):
            x, y, z = vector
            if axis == 0:
                # Rotate around the X axis.
                return (x, -z, y) if angle_sign == 1 else (x, z, -y)
            if axis == 1:
                # Rotate around the Y axis.
                return (z, y, -x) if angle_sign == 1 else (-z, y, x)
            # Rotate around the Z axis.
            return (-y, x, z) if angle_sign == 1 else (y, -x, z)

        old_faces = {
            face_name: list(stickers)
            for face_name, stickers in self.faces.items()
        }
        new_faces = {
            face_name: list(stickers)
            for face_name, stickers in old_faces.items()
        }

        for source_face in ("U", "R", "F", "D", "L", "B"):
            for index, color in enumerate(old_faces[source_face]):
                position, normal = sticker_geometry(source_face, index)

                # Only stickers on the turned outer layer move.
                if position[axis] * outward_sign == 1:
                    position = rotate_vector(position)
                    normal = rotate_vector(normal)

                destination = geometry_to_slot.get((position, normal))
                if destination is None:
                    turn_suffix = "" if clockwise else "'"
                    raise RuntimeError(
                        f"Could not map sticker {source_face}[{index}] "
                        f"after {face}{turn_suffix}"
                    )

                dest_face, dest_index = destination
                new_faces[dest_face][dest_index] = color

        self.faces = new_faces

    def render(self, frame, center_x, center_y, scale, rot_x, rot_y):
        angle_x = np.radians(rot_x)
        angle_y = np.radians(rot_y)
        cos_x, sin_x = np.cos(angle_x), np.sin(angle_x)
        cos_y, sin_y = np.cos(angle_y), np.sin(angle_y)

        rotation_x = np.array(
            [
                [1, 0, 0],
                [0, cos_x, -sin_x],
                [0, sin_x, cos_x],
            ]
        )
        rotation_y = np.array(
            [
                [cos_y, 0, sin_y],
                [0, 1, 0],
                [-sin_y, 0, cos_y],
            ]
        )
        view_rotation = rotation_y @ rotation_x

        cell_step = scale / 3.0
        face_polygons = []

        anim_angle = 0.0
        if self.animating:
            progress_eased = np.sin(self.anim_progress * np.pi / 2)
            anim_angle = progress_eased * (np.pi / 2) * self.anim_quarter_turns
            if not self.anim_clockwise:
                anim_angle = -anim_angle

        def get_slice_rotation_matrix(face, angle):
            if angle == 0.0:
                return np.eye(3)
            cosine, sine = np.cos(angle), np.sin(angle)
            if face == "U":
                return np.array(
                    [
                        [cosine, 0, sine],
                        [0, 1, 0],
                        [-sine, 0, cosine],
                    ]
                )
            elif face == "D":
                return np.array(
                    [
                        [cosine, 0, -sine],
                        [0, 1, 0],
                        [sine, 0, cosine],
                    ]
                )
            elif face == "F":
                # Front clockwise is -90 degrees around +Z.
                return np.array(
                    [
                        [cosine, sine, 0],
                        [-sine, cosine, 0],
                        [0, 0, 1],
                    ]
                )
            elif face == "B":
                # Back clockwise is +90 degrees around +Z.
                return np.array(
                    [
                        [cosine, -sine, 0],
                        [sine, cosine, 0],
                        [0, 0, 1],
                    ]
                )
            elif face == "L":
                return np.array(
                    [
                        [1, 0, 0],
                        [0, cosine, -sine],
                        [0, sine, cosine],
                    ]
                )
            elif face == "R":
                return np.array(
                    [
                        [1, 0, 0],
                        [0, cosine, sine],
                        [0, -sine, cosine],
                    ]
                )
            return np.eye(3)

        slice_rotation = (
            get_slice_rotation_matrix(self.anim_face, anim_angle)
            if self.animating
            else np.eye(3)
        )

        def add_facelet(points_3d, color_key, is_in_slice):
            transformed_points = []
            for point in points_3d:
                if is_in_slice:
                    point = point @ slice_rotation.T
                transformed_points.append(point @ view_rotation.T)

            average_z = np.mean([point[2] for point in transformed_points])
            projected_points = [
                (int(center_x + point[0]), int(center_y + point[1]))
                for point in transformed_points
            ]
            bgr = STICKER_BGR.get(color_key, (80, 80, 80))
            face_polygons.append((average_z, projected_points, bgr))

        for x in range(3):
            for y in range(3):
                for z in range(3):
                    cube_x = (x - 1) * cell_step
                    cube_y = (y - 1) * cell_step
                    cube_z = (z - 1) * cell_step
                    half_sticker_size = cell_step * 0.46
                    left_x = cube_x - half_sticker_size
                    right_x = cube_x + half_sticker_size
                    lower_y = cube_y - half_sticker_size
                    upper_y = cube_y + half_sticker_size
                    sticker_front_z = cube_z + half_sticker_size
                    sticker_back_z = cube_z - half_sticker_size
                    front_face_z = cube_z + cell_step / 2
                    back_face_z = cube_z - cell_step / 2
                    left_face_x = cube_x - cell_step / 2
                    right_face_x = cube_x + cell_step / 2
                    top_face_y = cube_y + cell_step / 2
                    bottom_face_y = cube_y - cell_step / 2

                    is_slice = False
                    if self.animating:
                        # y=2 is Up (Top), y=0 is Down (Bottom)
                        if self.anim_face == "U" and y == 2:
                            is_slice = True
                        elif self.anim_face == "D" and y == 0:
                            is_slice = True
                        elif self.anim_face == "F" and z == 2:
                            is_slice = True
                        elif self.anim_face == "B" and z == 0:
                            is_slice = True
                        elif self.anim_face == "L" and x == 0:
                            is_slice = True
                        elif self.anim_face == "R" and x == 2:
                            is_slice = True

                    # The sticker indices follow the displayed face orientation.
                    if y == 2:
                        sticker_index = x + z * 3
                        points = [
                            [left_x, top_face_y, sticker_back_z],
                            [right_x, top_face_y, sticker_back_z],
                            [right_x, top_face_y, sticker_front_z],
                            [left_x, top_face_y, sticker_front_z],
                        ]
                        add_facelet(points, self.faces["U"][sticker_index], is_slice)

                    if y == 0:
                        sticker_index = x + (2 - z) * 3
                        points = [
                            [left_x, bottom_face_y, sticker_front_z],
                            [right_x, bottom_face_y, sticker_front_z],
                            [right_x, bottom_face_y, sticker_back_z],
                            [left_x, bottom_face_y, sticker_back_z],
                        ]
                        add_facelet(points, self.faces["D"][sticker_index], is_slice)

                    if z == 2:
                        sticker_index = x + (2 - y) * 3
                        points = [
                            [left_x, lower_y, front_face_z],
                            [right_x, lower_y, front_face_z],
                            [right_x, upper_y, front_face_z],
                            [left_x, upper_y, front_face_z],
                        ]
                        add_facelet(points, self.faces["F"][sticker_index], is_slice)

                    if z == 0:
                        sticker_index = (2 - x) + (2 - y) * 3
                        points = [
                            [right_x, lower_y, back_face_z],
                            [left_x, lower_y, back_face_z],
                            [left_x, upper_y, back_face_z],
                            [right_x, upper_y, back_face_z],
                        ]
                        add_facelet(points, self.faces["B"][sticker_index], is_slice)

                    if x == 0:
                        sticker_index = z + (2 - y) * 3
                        points = [
                            [left_face_x, lower_y, sticker_front_z],
                            [left_face_x, lower_y, sticker_back_z],
                            [left_face_x, upper_y, sticker_back_z],
                            [left_face_x, upper_y, sticker_front_z],
                        ]
                        add_facelet(points, self.faces["L"][sticker_index], is_slice)

                    if x == 2:
                        sticker_index = (2 - z) + (2 - y) * 3
                        points = [
                            [right_face_x, lower_y, sticker_back_z],
                            [right_face_x, lower_y, sticker_front_z],
                            [right_face_x, upper_y, sticker_front_z],
                            [right_face_x, upper_y, sticker_back_z],
                        ]
                        add_facelet(points, self.faces["R"][sticker_index], is_slice)

        face_polygons.sort(key=lambda polygon: polygon[0])
        for _, projected_points, bgr in face_polygons:
            polygon_points = np.array(projected_points, np.int32)
            cv2.fillConvexPoly(frame, polygon_points, bgr)
            cv2.polylines(
                frame,
                [polygon_points],
                True,
                (35, 35, 35),
                1,
                cv2.LINE_AA,
            )

# Application state and input handling
cube_3d = RubiksCube3D()
mouse_dragging = False
last_mouse_pos = (0, 0)
orbit_rot_x = 25.0
orbit_rot_y = -35.0


def mouse_callback(event, x, y, flags, param):
    global mouse_dragging, last_mouse_pos
    global orbit_rot_x, orbit_rot_y

    # Left-click and drag to orbit the cube.
    if event == cv2.EVENT_LBUTTONDOWN:
        mouse_dragging = True
        last_mouse_pos = (x, y)

    elif event == cv2.EVENT_MOUSEMOVE and mouse_dragging:
        dx = x - last_mouse_pos[0]
        dy = y - last_mouse_pos[1]

        # A lower sensitivity gives more precise control.
        sensitivity = 0.40
        orbit_rot_y += dx * sensitivity
        # No vertical limit: the cube can be rotated freely over the top
        # and bottom, including upside-down viewpoints.
        orbit_rot_x -= dy * sensitivity

        last_mouse_pos = (x, y)

    elif event == cv2.EVENT_LBUTTONUP:
        mouse_dragging = False


FACE_NAMES = ["Up (White)", "Right", "Front", "Down", "Left", "Back"]
FACE_KEYS = ["U", "R", "F", "D", "L", "B"]

CALIB_COLORS = [
    ("White (U)", "W"),
    ("Yellow (D)", "Y"),
    ("Red (R)", "R"),
    ("Orange (L)", "O"),
    ("Blue (B)", "B"),
    ("Green (F)", "G"),
]


captured_faces = {}
current_face_index = 0
solution_moves = []
current_move_index = 0
app_state = "SCANNING"
error_message = ""
calib_index = 0


cv2.namedWindow("Rubik's Cube Solver")
cv2.setMouseCallback("Rubik's Cube Solver", mouse_callback)

cap = cv2.VideoCapture(app_config["camera"].get("device_index", 0))

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    height, width, _ = frame.shape

    box_size = 270
    start_x = (width - box_size) // 2
    start_y = (height - box_size) // 2 + 10
    cell_size = box_size // 3

    draw_glass_panel(frame, 0, 0, width, 60, alpha=0.75)

    if app_state == "SCANNING":
        lab_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        preview_colors = []

        current_target = FACE_NAMES[current_face_index]
        cv2.putText(
            frame,
            f"SCANNER  |  Face {current_face_index + 1}/6: {current_target}",
            (25, 38),
            cv2.FONT_HERSHEY_DUPLEX,
            0.75,
            (255, 255, 255),
            1,
        )

        for row in range(3):
            for col in range(3):
                x1 = start_x + (col * cell_size)
                y1 = start_y + (row * cell_size)
                x2 = x1 + cell_size
                y2 = y1 + cell_size

                center_x = x1 + (cell_size // 2)
                center_y = y1 + (cell_size // 2)

                if current_face_index == 0 and row == 1 and col == 1:
                    color_letter = "W"
                    cp_x, cp_y, patch_radius = center_x, center_y, 8
                else:
                    patch_radius = 8
                    cp_x = max(patch_radius, min(center_x, width - patch_radius))
                    cp_y = max(patch_radius, min(center_y, height - patch_radius))

                    patch = lab_frame[
                        cp_y - patch_radius : cp_y + patch_radius,
                        cp_x - patch_radius : cp_x + patch_radius,
                    ]

                    if patch.size > 0:
                        pixels = patch.reshape(-1, 3)
                        median_lab = np.median(pixels, axis=0)
                    else:
                        median_lab = lab_frame[center_y, center_x]

                    color_letter = get_color_name(median_lab, app_config["colors"])

                preview_colors.append(color_letter)

                cv2.rectangle(
                    frame,
                    (cp_x - patch_radius, cp_y - patch_radius),
                    (cp_x + patch_radius, cp_y + patch_radius),
                    (255, 255, 255),
                    1,
                )

                border_color = (
                    (0, 60, 255)
                    if color_letter == "?"
                    else (200, 210, 220)
                )
                cv2.rectangle(
                    frame,
                    (x1 + 3, y1 + 3),
                    (x2 - 3, y2 - 3),
                    border_color,
                    2,
                )

                badge_color = STICKER_BGR.get(color_letter, (80, 80, 80))
                cv2.circle(frame, (x1 + 18, y1 + 18), 10, badge_color, -1)
                cv2.circle(frame, (x1 + 18, y1 + 18), 10, (30, 30, 30), 1)

        draw_glass_panel(frame, 20, height - 65, width - 20, height - 15)
        if error_message:
            cv2.putText(
                frame,
                error_message,
                (40, height - 33),
                cv2.FONT_HERSHEY_DUPLEX,
                0.6,
                (80, 100, 255),
                1,
            )
        else:
            controls_text = "[SPACE] Capture | [C] Calibrate Colors | [R] Reset | [Q] Quit"
            cv2.putText(
                frame,
                controls_text,
                (30, height - 33),
                cv2.FONT_HERSHEY_DUPLEX,
                0.52,
                (220, 220, 220),
                1,
            )

    elif app_state == "CALIBRATING":
        lab_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        color_name_label, color_code = CALIB_COLORS[calib_index]

        cv2.putText(
            frame,
            f"CALIBRATION ({calib_index + 1}/6)  |  "
            f"Hold center tile: {color_name_label}",
            (20, 38),
            cv2.FONT_HERSHEY_DUPLEX,
            0.65,
            (0, 230, 255),
            1,
        )

        t_size = 30
        tx1, ty1 = width // 2 - t_size, height // 2 - t_size
        tx2, ty2 = width // 2 + t_size, height // 2 + t_size
        cv2.rectangle(frame, (tx1, ty1), (tx2, ty2), (0, 230, 255), 2)

        draw_glass_panel(frame, 20, height - 65, width - 20, height - 15)
        cv2.putText(
            frame,
            "[SPACE] Sample Color | [ESC] Cancel Calibration",
            (40, height - 33),
            cv2.FONT_HERSHEY_DUPLEX,
            0.55,
            (220, 220, 220),
            1,
        )

    elif app_state == "SOLVING":
        cv2.putText(
            frame,
            "SOLUTION GUIDE",
            (25, 38),
            cv2.FONT_HERSHEY_DUPLEX,
            0.75,
            (100, 255, 180),
            1,
        )
        draw_glass_panel(frame, 0, 60, width, 90, alpha=0.75)
        cv2.putText(
            frame,
            "Turn CW/CCW as viewed from the named face",
            (25, 82),
            cv2.FONT_HERSHEY_DUPLEX,
            0.48,
            (220, 220, 220),
            1,
        )

        for row in range(3):
            for col in range(3):
                x1 = start_x + (col * cell_size)
                y1 = start_y + (row * cell_size)
                cv2.rectangle(
                    frame,
                    (x1 + 2, y1 + 2),
                    (x1 + cell_size - 2, y1 + cell_size - 2),
                    (120, 120, 120),
                    1,
                )

        total_moves = len(solution_moves)
        if current_move_index < total_moves:
            raw_move = solution_moves[current_move_index]
            plain_text = get_move_description(raw_move)

            draw_move_arrow(frame, raw_move, start_x, start_y, box_size)

            bar_x1, bar_x2 = width - 260, width - 30
            progress_ratio = (current_move_index + 1) / total_moves
            cv2.rectangle(frame, (bar_x1, 22), (bar_x2, 38), (60, 60, 70), -1)
            progress_x = int(bar_x1 + (bar_x2 - bar_x1) * progress_ratio)
            cv2.rectangle(
                frame,
                (bar_x1, 22),
                (progress_x, 38),
                (100, 255, 180),
                -1,
            )

            draw_glass_panel(frame, 20, height - 105, width - 20, height - 15)
            cv2.putText(
                frame,
                f"Step {current_move_index + 1}/{total_moves}  "
                "([b/BKSP/LEFT/CTRL-Z to undo])",
                (40, height - 68),
                cv2.FONT_HERSHEY_DUPLEX,
                0.52,
                (0, 230, 255),
                1,
            )
            cv2.putText(
                frame,
                plain_text,
                (40, height - 35),
                cv2.FONT_HERSHEY_DUPLEX,
                0.58,
                (255, 255, 255),
                1,
            )

            cube_3d.update_animation()
            cube_3d.render(frame, width - 110, 140, 95, orbit_rot_x, orbit_rot_y)
            cv2.putText(
                frame,
                "3D Model (Drag to Orbit)",
                (width - 185, 215),
                cv2.FONT_HERSHEY_DUPLEX,
                0.4,
                (200, 200, 200),
                1,
            )
        else:
            draw_glass_panel(
                frame,
                40,
                height // 2 - 45,
                width - 40,
                height // 2 + 45,
                alpha=0.85,
            )
            cv2.putText(
                frame,
                "CUBE SOLVED!  Press [Q] to exit or [R] to scan again",
                (65, height // 2 + 8),
                cv2.FONT_HERSHEY_DUPLEX,
                0.65,
                (100, 255, 180),
                1,
            )

    display_scale = min(
        MAX_DISPLAY_WIDTH / width,
        MAX_DISPLAY_HEIGHT / height,
        1.0,
    )
    if display_scale < 1.0:
        display_frame = cv2.resize(
            frame,
            (int(width * display_scale), int(height * display_scale)),
            interpolation=cv2.INTER_AREA,
        )
    else:
        display_frame = frame
    cv2.imshow("Rubik's Cube Solver", display_frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("r"):
        captured_faces.clear()
        current_face_index = 0
        current_move_index = 0
        app_state = "SCANNING"
        error_message = "Scan reset. Start from Face 1: Up (White)."

    if app_state == "SCANNING":
        if key == ord("c"):
            app_state = "CALIBRATING"
            calib_index = 0
            error_message = ""
        elif key == ord(" "):
            if "?" in preview_colors:
                error_message = (
                    "Unknown sticker (?) detected! Calibrate colors [C] "
                    "or adjust lighting."
                )
                continue

            error_message = ""
            face_key = FACE_KEYS[current_face_index]

            face_colors = preview_colors.copy()
            if face_key == "U":
                face_colors[4] = "W"

            captured_faces[face_key] = "".join(face_colors)
            current_face_index += 1

            if current_face_index >= 6:
                center_map = {
                    captured_faces[face_key][4]: face_key
                    for face_key in FACE_KEYS
                }

                if len(center_map) < 6:
                    captured_faces.clear()
                    current_face_index = 0
                    error_message = "Centers must be unique colors! Rescan."
                    continue

                full_string = ""
                try:
                    for face_key in FACE_KEYS:
                        face_string = captured_faces[face_key]
                        for color_letter in face_string:
                            if color_letter not in center_map:
                                raise ValueError(f"Invalid color {color_letter}")
                            full_string += center_map[color_letter]

                    valid_counts = all(
                        full_string.count(face_key) == 9
                        for face_key in FACE_KEYS
                    )
                    if not valid_counts:
                        raise ValueError("Count mismatch")

                    raw_solution = sv.solve(full_string, 0, 2)
                    solution_moves = [
                        normalize_move(move)
                        for move in raw_solution.split()
                        if move and not move.endswith("f)")
                    ]

                    cube_3d.set_scanned_faces(captured_faces)
                    app_state = "SOLVING"
                except Exception as e:
                    captured_faces.clear()
                    current_face_index = 0
                    error_message = f"Invalid state ({e}). Rescan faces!"

    elif app_state == "CALIBRATING":
        if key == 27:
            app_state = "SCANNING"
            error_message = "Calibration cancelled."
        elif key == ord(" "):
            patch = lab_frame[
                height // 2 - 15 : height // 2 + 15,
                width // 2 - 15 : width // 2 + 15,
            ]
            if patch.size > 0:
                median_lab = np.median(patch.reshape(-1, 3), axis=0)
                color_name_label, color_code = CALIB_COLORS[calib_index]

                app_config["colors"][color_code] = [
                    float(median_lab[0]),
                    float(median_lab[1]),
                    float(median_lab[2]),
                ]

                calib_index += 1
                if calib_index >= len(CALIB_COLORS):
                    save_config(app_config)
                    app_state = "SCANNING"
                    error_message = "LAB reference colors calibrated & saved to settings.json!"

    elif app_state == "SOLVING":
        if not cube_3d.animating:
            if (
                (key == ord(" ") or key == 83)
                and current_move_index < total_moves
            ):
                move_to_apply = solution_moves[current_move_index]
                cube_3d.start_animation(move_to_apply)
                current_move_index += 1
            elif (
                (key in [8, 127, 26] or key == ord("b") or key == 81)
                and current_move_index > 0
            ):
                current_move_index -= 1
                move_to_reverse = solution_moves[current_move_index]
                if len(move_to_reverse) == 1 or not move_to_reverse.endswith("2"):
                    reverse_suffix = "" if move_to_reverse.endswith("'") else "'"
                    reverse_move = move_to_reverse[0] + reverse_suffix
                else:
                    reverse_move = move_to_reverse
                cube_3d.start_animation(reverse_move)

cap.release()
cv2.destroyAllWindows()