# Author: Anas Gouda (anas.gouda@tu-dortmund.de)
# FLW, TU Dortmund, Germany
# Modified to support new dataset format

"""Manual annotation tool for datasets with new simplified format

Using RGB, Depth and Models the tool will generate pose annotations

Original repo: https://github.com/FLW-TUDO/3d_annotation_tool
Modified for new dataset format in /home/nexus/workspaces/lyra/t6

"""

import glob
import numpy as np
import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering
import os
import json
import cv2
import warnings

# PARAMETERS.
################################################################################
p = {
    # Folder containing the new dataset format.
    "dataset_path": "/home/nexus/workspaces/lyra/t7/9",
    # scene number to open tool on (for future multi-scene support)
    "start_scene_num": 0,
    # image number inside scene to open tool on
    "start_image_num" : 0,
}
################################################################################

dist = 0.002
deg = 1


class Dataset:
    def __init__(self, dataset_path):
        self.dataset_path = dataset_path
        self.scenes_path = dataset_path  # In new format, data is directly in the folder
        self.objects_path = dataset_path  # Models are also in the same folder


class AnnotationScene:
    def __init__(self, scene_point_cloud, scene_num, image_num):
        self.annotation_scene = scene_point_cloud
        self.scene_num = scene_num
        self.image_num = image_num

        self.obj_list = list()

    def add_obj(self, obj_geometry, obj_name, obj_instance, transform=np.identity(4)):
        self.obj_list.append(
            self.SceneObject(obj_geometry, obj_name, obj_instance, transform)
        )

    def get_objects(self):
        return self.obj_list[:]

    def remove_obj(self, index):
        self.obj_list.pop(index)

    class SceneObject:
        def __init__(self, obj_geometry, obj_name, obj_instance, transform):
            self.obj_geometry = obj_geometry
            self.obj_name = obj_name
            self.obj_instance = obj_instance
            self.transform = transform


class Settings:
    UNLIT = "defaultUnlit"

    def __init__(self):
        self.bg_color = gui.Color(1, 1, 1)
        self.show_axes = False
        self.highlight_obj = True

        self.apply_material = True  # clear to False after processing

        self.scene_material = rendering.MaterialRecord()
        self.scene_material.base_color = [0.9, 0.9, 0.9, 1.0]
        self.scene_material.shader = Settings.UNLIT

        self.annotation_obj_material = rendering.MaterialRecord()
        self.annotation_obj_material.base_color = [0.9, 0.3, 0.3, 1.0]
        self.annotation_obj_material.shader = Settings.UNLIT


class AppWindow:
    MENU_OPEN = 1
    MENU_EXPORT = 2
    MENU_QUIT = 3
    MENU_SHOW_SETTINGS = 11
    MENU_ABOUT = 21

    MATERIAL_NAMES = ["Unlit"]
    MATERIAL_SHADERS = [Settings.UNLIT]

    def _apply_settings(self):
        bg_color = [
            self.settings.bg_color.red,
            self.settings.bg_color.green,
            self.settings.bg_color.blue,
            self.settings.bg_color.alpha,
        ]
        self._scene.scene.set_background(bg_color)
        self._scene.scene.show_axes(self.settings.show_axes)

        if self.settings.apply_material:
            self._scene.scene.modify_geometry_material(
                "annotation_scene", self.settings.scene_material
            )
            self.settings.apply_material = False

        self._show_axes.checked = self.settings.show_axes
        self._highlight_obj.checked = self.settings.highlight_obj
        self._point_size.double_value = self.settings.scene_material.point_size

    def _on_layout(self, layout_context):
        r = self.window.content_rect
        self._scene.frame = r
        width = 17 * layout_context.theme.font_size
        height = min(
            r.height,
            self._settings_panel.calc_preferred_size(
                layout_context, gui.Widget.Constraints()
            ).height,
        )
        self._settings_panel.frame = gui.Rect(r.get_right() - width, r.y, width, height)

    def __init__(self, width, height, scenes):
        self.scenes = scenes
        self.settings = Settings()

        self.window = gui.Application.instance.create_window(
            "Simple annotation tool", width, height
        )
        w = self.window  # to make the code more concise

        # 3D widget
        self._scene = gui.SceneWidget()
        self._scene.scene = rendering.Open3DScene(w.renderer)

        # ---- Settings panel ----
        em = w.theme.font_size
        separation_height = int(round(0.5 * em))

        self._settings_panel = gui.Vert(
            0, gui.Margins(0.25 * em, 0.25 * em, 0.25 * em, 0.25 * em)
        )

        view_ctrls = gui.CollapsableVert("View control", 0, gui.Margins(em, 0, 0, 0))
        view_ctrls.set_is_open(True)

        self._show_axes = gui.Checkbox("Show axes")
        self._show_axes.set_on_checked(self._on_show_axes)
        view_ctrls.add_child(self._show_axes)

        self._highlight_obj = gui.Checkbox("Highligh annotation objects")
        self._highlight_obj.set_on_checked(self._on_highlight_obj)
        view_ctrls.add_child(self._highlight_obj)

        self._point_size = gui.Slider(gui.Slider.INT)
        self._point_size.set_limits(1, 5)
        self._point_size.set_on_value_changed(self._on_point_size)

        grid = gui.VGrid(2, 0.25 * em)
        grid.add_child(gui.Label("Point size"))
        grid.add_child(self._point_size)
        view_ctrls.add_child(grid)

        self._settings_panel.add_child(view_ctrls)
        # ----

        w.set_on_layout(self._on_layout)
        w.add_child(self._scene)
        w.add_child(self._settings_panel)

        # 3D Annotation tool options
        annotation_objects = gui.CollapsableVert(
            "Annotation Objects", 0.33 * em, gui.Margins(em, 0, 0, 0)
        )
        annotation_objects.set_is_open(True)
        self._meshes_available = gui.ListView()
        self._meshes_used = gui.ListView()
        add_mesh_button = gui.Button("Add Mesh")
        remove_mesh_button = gui.Button("Remove Mesh")
        add_mesh_button.set_on_clicked(self._add_mesh)
        remove_mesh_button.set_on_clicked(self._remove_mesh)
        annotation_objects.add_child(self._meshes_available)
        annotation_objects.add_child(add_mesh_button)
        annotation_objects.add_child(self._meshes_used)
        annotation_objects.add_child(remove_mesh_button)
        self._settings_panel.add_child(annotation_objects)

        self._scene_control = gui.CollapsableVert(
            "Scene Control", 0.33 * em, gui.Margins(em, 0, 0, 0)
        )
        self._scene_control.set_is_open(True)

        self._scene_info_label = gui.Label("Current scene info")
        self._scene_control.add_child(self._scene_info_label)

        self._settings_panel.add_child(self._scene_control)
        refine_position = gui.Button("Refine position")
        refine_position.set_on_clicked(self._on_refine)
        generate_save_annotation = gui.Button("Save pose annotation")
        generate_save_annotation.set_on_clicked(self._on_generate)
        self._scene_control.add_child(refine_position)
        self._scene_control.add_child(generate_save_annotation)

        # ---- Menu ----
        if gui.Application.instance.menubar is None:
            file_menu = gui.Menu()
            file_menu.add_separator()
            file_menu.add_item("Quit", AppWindow.MENU_QUIT)
            settings_menu = gui.Menu()
            settings_menu.set_checked(AppWindow.MENU_SHOW_SETTINGS, True)
            help_menu = gui.Menu()
            help_menu.add_item("About", AppWindow.MENU_ABOUT)

            menu = gui.Menu()
            menu.add_menu("File", file_menu)
            menu.add_menu("Help", help_menu)
            gui.Application.instance.menubar = menu

        w.set_on_menu_item_activated(AppWindow.MENU_QUIT, self._on_menu_quit)
        w.set_on_menu_item_activated(AppWindow.MENU_ABOUT, self._on_menu_about)
        # ----

        # ---- annotation tool settings ----
        self._on_point_size(1)  # set default size to 1

        self._apply_settings()

        self._annotation_scene = None

        # set callbacks for key control
        self._scene.set_on_key(self._transform)

        self._left_shift_modifier = False

    def _update_scene_info(self):
        info_text = f"Dataset: {os.path.basename(self.scenes.dataset_path)}"
        self._scene_info_label.text = info_text

    def _transform(self, event):
        if event.is_repeat:
            return gui.Widget.EventCallbackResult.HANDLED

        if event.key == gui.KeyName.LEFT_SHIFT:
            if event.type == gui.KeyEvent.DOWN:
                self._left_shift_modifier = True
            elif event.type == gui.KeyEvent.UP:
                self._left_shift_modifier = False
            return gui.Widget.EventCallbackResult.HANDLED

        # if ctrl is pressed then increase translation and angle values
        global dist, deg
        if event.key == gui.KeyName.LEFT_CONTROL:
            if event.type == gui.KeyEvent.DOWN:
                dist = 0.05
                deg = 90
            elif event.type == gui.KeyEvent.UP:
                dist = 0.005
                deg = 1
            return gui.Widget.EventCallbackResult.HANDLED

        # if no active_mesh selected print error
        if self._meshes_used.selected_index == -1:
            self._on_error("No objects are highlighted in scene meshes")
            return gui.Widget.EventCallbackResult.HANDLED

        def move(x, y, z, rx, ry, rz):
            self._annotation_changed = True

            objects = self._annotation_scene.get_objects()
            active_obj = objects[self._meshes_used.selected_index]
            # translation or rotation
            if x != 0 or y != 0 or z != 0:
                h_transform = np.array(
                    [[1, 0, 0, x], [0, 1, 0, y], [0, 0, 1, z], [0, 0, 0, 1]]
                )
            else:  # elif rx!=0 or ry!=0 or rz!=0:
                center = active_obj.obj_geometry.get_center()
                rot_mat_obj_center = (
                    active_obj.obj_geometry.get_rotation_matrix_from_xyz((rx, ry, rz))
                )
                T_neg = np.vstack(
                    (np.hstack((np.identity(3), -center.reshape(3, 1))), [0, 0, 0, 1])
                )
                R = np.vstack(
                    (np.hstack((rot_mat_obj_center, [[0], [0], [0]])), [0, 0, 0, 1])
                )
                T_pos = np.vstack(
                    (np.hstack((np.identity(3), center.reshape(3, 1))), [0, 0, 0, 1])
                )
                h_transform = np.matmul(T_pos, np.matmul(R, T_neg))
            active_obj.obj_geometry.transform(h_transform)
            center = active_obj.obj_geometry.get_center()
            self._scene.scene.remove_geometry(active_obj.obj_name)
            self._scene.scene.add_geometry(
                active_obj.obj_name,
                active_obj.obj_geometry,
                self.settings.annotation_obj_material,
                add_downsampled_copy_for_fast_rendering=True,
            )
            # update values stored of object
            active_obj.transform = np.matmul(h_transform, active_obj.transform)

        if event.type == gui.KeyEvent.DOWN:  # only move objects with down strokes
            # Refine
            if event.key == gui.KeyName.R:
                self._on_refine()
            # Translation
            if not self._left_shift_modifier:
                if event.key == gui.KeyName.L:
                    print("L pressed: translate in +ve X direction")
                    move(dist, 0, 0, 0, 0, 0)
                elif event.key == gui.KeyName.H:
                    print("H pressed: translate in -ve X direction")
                    move(-dist, 0, 0, 0, 0, 0)
                elif event.key == gui.KeyName.J:
                    print("Comma pressed: translate in +ve Y direction")
                    move(0, dist, 0, 0, 0, 0)
                elif event.key == gui.KeyName.K:
                    print("I pressed: translate in -ve Y direction")
                    move(0, -dist, 0, 0, 0, 0)
                elif event.key == gui.KeyName.COMMA:
                    print("K pressed: translate in +ve Z direction")
                    move(0, 0, dist, 0, 0, 0)
                elif event.key == gui.KeyName.I:
                    print("J pressed: translate in -ve Z direction")
                    move(0, 0, -dist, 0, 0, 0)
            # Rotation - keystrokes are not in same order as translation to make movement more human intuitive
            else:
                print("Left-Shift is clicked; rotation mode")
                if event.key == gui.KeyName.K:
                    print("L pressed: rotate around +ve X direction")
                    move(0, 0, 0, 0, 0, deg * np.pi / 180)
                elif event.key == gui.KeyName.J:
                    print("H pressed: rotate around -ve X direction")
                    move(0, 0, 0, 0, 0, -deg * np.pi / 180)
                elif event.key == gui.KeyName.H:
                    print("K pressed: rotate around +ve Y direction")
                    move(0, 0, 0, 0, deg * np.pi / 180, 0)
                elif event.key == gui.KeyName.L:
                    print("J pressed: rotate around -ve Y direction")
                    move(0, 0, 0, 0, -deg * np.pi / 180, 0)
                elif event.key == gui.KeyName.COMMA:
                    print("Comma pressed: rotate around +ve Z direction")
                    move(0, 0, 0, deg * np.pi / 180, 0, 0)
                elif event.key == gui.KeyName.I:
                    print("I pressed: rotate around -ve Z direction")
                    move(0, 0, 0, -deg * np.pi / 180, 0, 0)

        return gui.Widget.EventCallbackResult.HANDLED

    def _on_refine(self):
        self._annotation_changed = True

        # if no active_mesh selected print error
        if self._meshes_used.selected_index == -1:
            self._on_error("No objects are highlighted in scene meshes")
            return gui.Widget.EventCallbackResult.HANDLED

        target = self._annotation_scene.annotation_scene
        objects = self._annotation_scene.get_objects()
        active_obj = objects[self._meshes_used.selected_index]
        source = active_obj.obj_geometry

        trans_init = np.identity(4)
        threshold = 0.004
        radius = 0.002
        target.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=radius * 2, max_nn=30)
        )
        source.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=radius * 2, max_nn=30)
        )
        reg = o3d.pipelines.registration.registration_icp(
            source,
            target,
            threshold,
            trans_init,
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50),
        )

        active_obj.obj_geometry.transform(reg.transformation)
        # active_obj.obj_geometry.paint_uniform_color([0,1,0])  # Debug
        self._scene.scene.remove_geometry(active_obj.obj_name)
        self._scene.scene.add_geometry(
            active_obj.obj_name,
            active_obj.obj_geometry,
            self.settings.annotation_obj_material,
            add_downsampled_copy_for_fast_rendering=True,
        )
        active_obj.transform = np.matmul(reg.transformation, active_obj.transform)

    def _on_generate(self):
        """Save pose annotation in new format"""
        if not self._annotation_scene or not self._annotation_scene.get_objects():
            self._on_error("No objects to save")
            return
            
        # Find the base filename from existing files
        rgb_files = glob.glob(os.path.join(self.scenes.dataset_path, "*_rgb.png"))
        if not rgb_files:
            self._on_error("No RGB file found to determine filename")
            return
            
        base_filename = os.path.basename(rgb_files[0]).replace("_rgb.png", "")
        pose_path = os.path.join(self.scenes.dataset_path, f"{base_filename}_pose.txt")
        
        # Get the first (and likely only) object
        objects = self._annotation_scene.get_objects()
        if len(objects) > 0:
            obj = objects[0]  # Take first object
            transform_cam_to_object = obj.transform
            
            # Save as 4x4 transformation matrix
            with open(pose_path, 'w') as f:
                for i in range(4):
                    row = ' '.join([f"{transform_cam_to_object[i, j]:.18e}" for j in range(4)])
                    f.write(row + '\n')
                    
            print(f"Pose saved to: {pose_path}")
        else:
            self._on_error("No objects to save")

    def _on_error(self, err_msg):
        dlg = gui.Dialog("Error")

        em = self.window.theme.font_size
        dlg_layout = gui.Vert(em, gui.Margins(em, em, em, em))
        dlg_layout.add_child(gui.Label(err_msg))

        ok = gui.Button("OK")
        ok.set_on_clicked(self._on_about_ok)

        h = gui.Horiz()
        h.add_stretch()
        h.add_child(ok)
        h.add_stretch()
        dlg_layout.add_child(h)

        dlg.add_child(dlg_layout)
        self.window.show_dialog(dlg)

    def _on_show_axes(self, show):
        self.settings.show_axes = show
        self._apply_settings()

    def _on_highlight_obj(self, light):
        self.settings.highlight_obj = light
        if light:
            self.settings.annotation_obj_material.base_color = [0.9, 0.3, 0.3, 1.0]
        elif not light:
            self.settings.annotation_obj_material.base_color = [0.9, 0.9, 0.9, 1.0]

        self._apply_settings()

        # update current object visualization
        meshes = self._annotation_scene.get_objects()
        for mesh in meshes:
            self._scene.scene.modify_geometry_material(
                mesh.obj_name, self.settings.annotation_obj_material
            )

    def _on_point_size(self, size):
        self.settings.scene_material.point_size = int(size)
        self.settings.apply_material = True
        self._apply_settings()

    def _on_menu_quit(self):
        gui.Application.instance.quit()

    def _on_menu_about(self):
        # Show a simple dialog. Although the Dialog is actually a widget, you can
        # treat it similar to a Window for layout and put all the widgets in a
        # layout which you make the only child of the Dialog.
        em = self.window.theme.font_size
        dlg = gui.Dialog("About")

        # Add the text
        dlg_layout = gui.Vert(em, gui.Margins(em, em, em, em))
        dlg_layout.add_child(gui.Label("BOP manual annotation tool"))

        # Add the Ok button. We need to define a callback function to handle
        # the click.
        ok = gui.Button("OK")
        ok.set_on_clicked(self._on_about_ok)

        # We want the Ok button to be an the right side, so we need to add
        # a stretch item to the layout, otherwise the button will be the size
        # of the entire row. A stretch item takes up as much space as it can,
        # which forces the button to be its minimum size.
        h = gui.Horiz()
        h.add_stretch()
        h.add_child(ok)
        h.add_stretch()
        dlg_layout.add_child(h)

        dlg.add_child(dlg_layout)
        self.window.show_dialog(dlg)

    def _on_about_ok(self):
        self.window.close_dialog()

    def _obj_instance_count(self, mesh_to_add, meshes):
        types = [
            i[:-2] for i in meshes
        ]  # remove last 3 character as they present instance number (OBJ_INSTANCE)
        equal_values = [i for i in range(len(types)) if types[i] == mesh_to_add]
        count = 0
        if len(equal_values):
            indices = np.array(meshes)
            indices = indices[equal_values]
            indices = [int(x[-1]) for x in indices]
            count = max(indices) + 1
            # TODO change to fill the numbers missing in sequence
        return count

    def _add_mesh(self):
        if self._meshes_available.selected_index == -1:
            self._on_error("Please select a mesh from available meshes")
            return
            
        meshes = self._annotation_scene.get_objects()
        meshes = [i.obj_name for i in meshes]

        # Load the 3D model
        model_path = os.path.join(self.scenes.dataset_path, "obj.ply")
        if not os.path.exists(model_path):
            self._on_error("3D model file 'obj.ply' not found")
            return
            
        try:
            object_geometry = o3d.io.read_point_cloud(model_path)
            if len(object_geometry.points) == 0:
                self._on_error("Failed to load 3D model or model is empty")
                return
                
            # Scale from mm to meters if needed
            points = np.asarray(object_geometry.points)
            if np.max(np.abs(points)) > 10:  # Likely in mm
                object_geometry.points = o3d.utility.Vector3dVector(points / 1000.0)
                
        except Exception as e:
            self._on_error(f"Error loading 3D model: {e}")
            return
            
        # Position object in front of camera
        init_trans = np.identity(4)
        center = self._annotation_scene.annotation_scene.get_center()
        center[2] -= 0.2
        init_trans[0:3, 3] = center
        object_geometry.transform(init_trans)
        
        new_mesh_instance = self._obj_instance_count(
            self._meshes_available.selected_value, meshes
        )
        new_mesh_name = (
            str(self._meshes_available.selected_value) + "_" + str(new_mesh_instance)
        )
        
        self._scene.scene.add_geometry(
            new_mesh_name,
            object_geometry,
            self.settings.annotation_obj_material,
            add_downsampled_copy_for_fast_rendering=True,
        )
        self._annotation_scene.add_obj(
            object_geometry, new_mesh_name, new_mesh_instance, transform=init_trans
        )
        meshes = (
            self._annotation_scene.get_objects()
        )  # update list after adding current object
        meshes = [i.obj_name for i in meshes]
        self._meshes_used.set_items(meshes)
        self._meshes_used.selected_index = len(meshes) - 1

    def _remove_mesh(self):
        if not self._annotation_scene.get_objects():
            print("There are no object to be deleted.")
            return
        meshes = self._annotation_scene.get_objects()
        active_obj = meshes[self._meshes_used.selected_index]
        self._scene.scene.remove_geometry(active_obj.obj_name)  # remove mesh from scene
        self._annotation_scene.remove_obj(
            self._meshes_used.selected_index
        )  # remove mesh from class list
        # update list after adding removing object
        meshes = self._annotation_scene.get_objects()  # get new list after deletion
        meshes = [i.obj_name for i in meshes]
        self._meshes_used.set_items(meshes)

    def _make_point_cloud(self, rgb_img, depth_img, cam_K):
        # convert images to open3d types
        rgb_img_o3d = o3d.geometry.Image(cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB))
        depth_img_o3d = o3d.geometry.Image(depth_img)

        # convert image to point cloud
        intrinsic = o3d.camera.PinholeCameraIntrinsic(
            rgb_img.shape[1],  # width
            rgb_img.shape[0],  # height
            cam_K[0, 0],
            cam_K[1, 1],
            cam_K[0, 2],
            cam_K[1, 2],
        )
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            rgb_img_o3d, depth_img_o3d, depth_scale=1000.0, convert_rgb_to_intensity=False
        )
        pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, intrinsic)

        return pcd

    def scene_load(self):
        """Load scene data from new dataset format"""
        self._annotation_changed = False
        self._scene.scene.clear_geometry()
        
        dataset_path = self.scenes.dataset_path
        
        # Find RGB and depth images
        rgb_files = glob.glob(os.path.join(dataset_path, "*_rgb.png"))
        depth_files = glob.glob(os.path.join(dataset_path, "*_depth.png"))
        
        if not rgb_files or not depth_files:
            self._on_error("RGB or depth images not found")
            return
            
        rgb_path = rgb_files[0]
        depth_path = depth_files[0]
        
        # Load camera intrinsics
        intrinsic_files = glob.glob(os.path.join(dataset_path, "*_intrinsic_result_*.json"))
        if not intrinsic_files:
            self._on_error("Camera intrinsic file not found")
            return
            
        with open(intrinsic_files[0]) as f:
            intrinsic_data = json.load(f)
            cam_K = np.array(intrinsic_data["intrinsic_matrix"])

        # Load images
        rgb_img = cv2.imread(rgb_path)
        depth_img = cv2.imread(depth_path, -1)
        
        if rgb_img is None or depth_img is None:
            self._on_error("Failed to load images")
            return

        try:
            geometry = self._make_point_cloud(rgb_img, depth_img, cam_K)
        except Exception as e:
            print(f"Failed to load scene: {e}")
            self._on_error("Failed to create point cloud")
            return

        if geometry is not None:
            print("[Info] Successfully read scene")
            if not geometry.has_normals():
                geometry.estimate_normals()
            geometry.normalize_normals()
        else:
            print("[WARNING] Failed to read points")
            return

        try:
            self._scene.scene.add_geometry(
                "annotation_scene",
                geometry,
                self.settings.scene_material,
                add_downsampled_copy_for_fast_rendering=True,
            )
            bounds = geometry.get_axis_aligned_bounding_box()
            self._scene.setup_camera(60, bounds, bounds.get_center())
            center = np.array([0, 0, 0])
            eye = center + np.array([0, 0, -0.5])
            up = np.array([0, -1, 0])
            self._scene.look_at(center, eye, up)

            self._annotation_scene = AnnotationScene(geometry, 0, 0)
            self._meshes_used.set_items([])  # clear list from last loaded scene

            # Try to load existing pose if available
            base_filename = os.path.basename(rgb_path).replace("_rgb.png", "")
            pose_path = os.path.join(dataset_path, f"{base_filename}_pose.txt")
            
            if os.path.exists(pose_path):
                self._load_existing_pose(pose_path)

        except Exception as e:
            print(f"Error setting up scene: {e}")
            self._on_error(f"Error setting up scene: {e}")

        self._update_scene_info()

    def _load_existing_pose(self, pose_path):
        """Load existing pose annotation"""
        try:
            # Load transformation matrix
            transform = np.loadtxt(pose_path)
            if transform.shape != (4, 4):
                print("Invalid pose file format")
                return
                
            # Load the 3D model
            model_path = os.path.join(self.scenes.dataset_path, "obj.ply")
            if not os.path.exists(model_path):
                print("3D model file not found")
                return
                
            obj_geometry = o3d.io.read_point_cloud(model_path)
            if len(obj_geometry.points) == 0:
                print("Failed to load 3D model")
                return
                
            # Scale from mm to meters if needed
            points = np.asarray(obj_geometry.points)
            if np.max(np.abs(points)) > 10:  # Likely in mm
                obj_geometry.points = o3d.utility.Vector3dVector(points / 1000.0)
                
            obj_name = "obj_0"
            obj_instance = 0
            
            # Apply transformation
            obj_geometry_transformed = obj_geometry.transform(transform.copy())
            
            # Add to scene
            self._scene.scene.add_geometry(
                obj_name,
                obj_geometry_transformed,
                self.settings.annotation_obj_material,
                add_downsampled_copy_for_fast_rendering=True,
            )
            
            # Add to annotation scene
            self._annotation_scene.add_obj(
                obj_geometry_transformed, obj_name, obj_instance, transform
            )
            
            # Update UI
            self._meshes_used.set_items([obj_name])
            self._meshes_used.selected_index = 0
            
            print(f"Loaded existing pose from: {pose_path}")
            
        except Exception as e:
            print(f"Failed to load existing pose: {e}")

    def update_obj_list(self):
        model_names = self.load_model_names()
        self._meshes_available.set_items(model_names)

    def load_model_names(self):
        """Load model names from new format"""
        models_info_path = os.path.join(self.scenes.dataset_path, "models_info.json")
        if os.path.exists(models_info_path):
            try:
                with open(models_info_path) as f:
                    data = json.load(f)
                    # Extract model names from the info file
                    model_names = [f"obj_{obj_id}" for obj_id in data.keys()]
                    return model_names
            except Exception as e:
                print(f"Error loading models_info.json: {e}")
        
        # Fallback: look for .ply files
        ply_files = glob.glob(os.path.join(self.scenes.dataset_path, "*.ply"))
        if ply_files:
            model_names = [os.path.splitext(os.path.basename(f))[0] for f in ply_files]
            return model_names
        
        return ["obj"]  # Default fallback

    def _check_changes(self):
        if self._annotation_changed:
            self._on_error(
                "Annotation changed but not saved. Please save before exiting."
            )
            self._annotation_changed = False
            return True
        else:
            return False


def main():
    scenes = Dataset(p["dataset_path"])
    gui.Application.instance.initialize()
    w = AppWindow(2048, 1536, scenes)

    if os.path.exists(scenes.dataset_path):
        w.scene_load()
        w.update_obj_list()
    else:
        w.window.show_message_box(
            "Error",
            "Could not find dataset folder: " + scenes.dataset_path,
        )
        print("Could not find dataset folder")
        exit()

    # Run the event loop. This will not return until the last window is closed.
    gui.Application.instance.run()


if __name__ == "__main__":
    main()
