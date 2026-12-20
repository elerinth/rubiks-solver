# Rubik's Cube Camera Solver

A Python/OpenCV application that uses a camera to scan a physical Rubik's Cube,
solves it with a two-phase solver, and animates the solution.

## Repository files

- `rubiks_cube_fixed.py` - recommended/current entry point.
- `rubiks_legacy.py` - preserved original implementation.
- `settings.json` - camera and calibrated color settings.
- `twophase/` - project-local solver tables/data used by the solver.

The repository may contain the legacy script because it is unclear which of the
two scripts evolved from the other. The fixed script is the documented entry
point unless testing shows that the legacy script is preferred.

## Requirements

- Python 3
- A camera
- OpenCV
- NumPy
- A compatible `twophase.solver` installation

The `twophase` package is not represented by a known PyPI package name in this
project, so installation instructions for it may depend on how it was
installed. The project-local `twophase/` directory contains solver tables, not
the full package source.

Example environment setup:

```powershell
cd rubiks-solver
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python rubiks_cube_fixed.py
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.venv\Scripts\Activate.ps1
```

## Scanning a real cube

The program requests faces in this order:

1. **U** - Up
2. **R** - Right
3. **F** - Front
4. **D** - Down
5. **L** - Left
6. **B** - Back

The 3x3 preview represents the sticker positions on the requested physical face.
Keep the cube steady and hold the requested face close to parallel with the
camera. The face should fill the grid without strong shadows or glare.

### Physical orientation

Before scanning, choose and document a consistent physical convention. For
example, a practical convention is:

1. Start with U (the face marked white in the program) facing upward and F
   (green) toward you.
2. Scan U.
3. Keep the cube as a whole oriented consistently and rotate it so R faces the
   camera. Do not rotate only one layer.
4. Continue presenting F, D, L, and B.

The exact top and left side seen by the camera must remain consistent with the
solver's facelet convention. A face rotated 90 degrees can still look plausible
and produce an invalid or unsolvable state. Because the camera view is mirrored
in the application, use the visible preview and verify the orientation carefully.

### Recommended rotation procedure

- Keep the cube assembled; do not rotate or rearrange stickers individually.
- Rotate the whole cube for each face.
- Keep each sticker face roughly perpendicular to the camera.
- Match the physical face to the on-screen top-left and top-right positions.
- Avoid turning only the top or front layer while changing faces.

### Validate against a solved cube

The safest setup check is to scan a solved cube:

1. Calibrate the six colors.
2. Scan all six faces using the same physical convention.
3. The six centers should map uniquely to U, R, F, D, L, and B.
4. If a solved cube is reported invalid or produces nonsensical moves, first
   check face orientation and sticker order before changing solver code.

## Calibration

Even lighting and minimal glare are important. In scanning mode:

- Press `C` to enter calibration.
- Follow the on-screen calibration prompts.
- Point the indicated color at the center patch.
- Press `Space` to sample each color.

Calibration is camera- and lighting-dependent. Review `settings.json` before
committing calibrated values, since it may contain machine-specific camera or
color data.

## Controls

- `C` - enter calibration.
- `Space` - capture the requested face or advance as prompted.
- `R` - reset the scan.
- `Q` or `Esc` - exit where implemented.

## Notes on solver tables

The `twophase/` directory contains precomputed solver tables or related data.
Keep them if the application requires them at runtime or cannot regenerate
them. Do not confuse these extensionless data files with Python `.pyc`
bytecode caches.

## GitHub uploads

Do not upload `__pycache__/`, `.pyc`/`.pyo` bytecode, or virtual-environment
folders. The included `.gitignore` excludes these. Review camera/device-specific
settings and calibration data before publishing.
