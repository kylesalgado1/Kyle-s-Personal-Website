# Lavender sunset environment

A stylized 3D interpretation of the supplied photograph's background: golden hills, terracotta-roofed houses, a winding road, olive trees, dry grasses, and a lavender sunset. No person is included. The layout is an artistic reconstruction, not a surveyed recreation of the photographed location.

## Open in Blender

Open `sunset-environment.blend` with Blender 4.3 or newer. Press Numpad 0 for the composed camera view. Use the middle mouse button to orbit. Space plays the 150-frame canopy breeze animation. Render with F12. The sky image is packed into the Blender file.

## Use on a website

`sunset-environment.glb` contains the meshes, materials, packed sky texture, camera, light, and canopy animations. Load it with your web renderer's glTF loader and play the animation clips. The sky dome is actual geometry surrounding the scene; disable its shadow casting in your web renderer. The Blender World lighting and procedural ground shader do not transfer fully through glTF, so browser lighting and ground appearance need adjustment. Tree movement is a five-second authored breeze cycle; cursor navigation and moving stars are website features to add separately.

## Included files

- `sunset-environment.blend`: editable source scene, lighting, camera, and animation.
- `sunset-environment.glb`: model for web use and other 3D tools.
- `sunset-preview.png`: rendered camera preview.
- `sunset-sky.jpg`: sky texture derived from the sky-only portion of the reference photo.
- `create_scene.py`: reproducible Blender scene builder; run `blender -b --python create_scene.py`.
- `test_environment.py`: asset checks; run `python -m unittest test_environment.py`.
