from enum import unique

import numpy as np
import os
import open3d as o3d
import json
# from ysutils.util_image import undistort_auto

from M18proc import POSE_WAYMO2CV, POSE_WAYMO2GL,image_heights, image_widths, downsample_factors


import shutil
import glob
import cv2
import math
import matplotlib.pyplot as plt

VELOCITY_THRESHOLD = 0.001
PURE_2DOBJ = False
LIDAR_COLOR_FROM_CAM = [0,1,2,3,4,9]
MAX_FRAME_LIDAR_POINTS = -1
USE_LIDAR_TYPE = [1,5]
DEBUG=True
UPDATE_EXTRINSICS = False


from M18proc import gys_cameras_type as cameras_type, gys_lidar_type as lidar_type, gys_additonal_extrinsics_mapper as additonal_extrinsics_mapper

# if UPDATE_EXTRINSICS:
# else:
#     from M18proc import additonal_extrinsics_mapper,cameras_type, lidar_type

class argment_class:
    def __init__(self):
        # self.input = '/home/yusen/Downloads/yswang_data3/repair0330/clip_M18-2_07_20251230162345_DF'
        # self.output = '/home/yusen/Downloads/yswang_data3/repair0330/pose0330_clip_M18-2_07_20251230162345_DF'
        self.input = '/mnt/iag/yuanweizhong/datasets/clip_M18-2_07_20251223101256_DF'
        self.output = '/mnt/iag/yuanweizhong/datasets/candelete_clip_M18-2_07_20251223101256_DF'
        self.bev_folder = 'result'
        # self.downsample = False
        self.test_frame = range(0,298,5) # 226,232  12 23
        self.addtional_extrinsics_folder = "" #'/home/yusen/Downloads/yswang_data3/M817_Car_07_1230_11V_7Lidar'
        self.addtional_extrin = {}
        if os.path.exists(self.addtional_extrinsics_folder) and UPDATE_EXTRINSICS:
            self.read_additional_extrinsics()
        os.makedirs(os.path.join(self.output, 'lidar_depth'), exist_ok=True)
        os.makedirs(os.path.join(self.output, 'intensity'), exist_ok=True)
    
    def read_additional_extrinsics(self):
        """读取额外的相机外参文件"""
        camera_fs = os.listdir(os.path.join(self.addtional_extrinsics_folder, 'camera'))
        lidar_fs = os.listdir(os.path.join(self.addtional_extrinsics_folder, 'lidar'))
        # 检查是否符合格式
        
        for camf in camera_fs:
            with open(os.path.join(self.addtional_extrinsics_folder, 'camera', camf), 'r') as f:
                data = json.load(f)
                map_name = additonal_extrinsics_mapper[camf]
                self.addtional_extrin[map_name] = data
        for lidarf in lidar_fs:
            with open(os.path.join(self.addtional_extrinsics_folder, 'lidar', lidarf), 'r') as f:
                map_name = additonal_extrinsics_mapper[lidarf]
                data = json.load(f)
                self.addtional_extrin[map_name] = data

    def load_json(self,bev_file):
        info = json.load(open(bev_file, 'r'))
        if UPDATE_EXTRINSICS:
            if 'ego2global_transformation_matrix' in info:
                ego2global_transformation_matrix = info['ego2global_transformation_matrix']
            if 'sensors' in info and 'lidar' in info['sensors']:
                lidars = info['sensors']['lidar']
                for lidar_name, lidar_data in lidars.items():
                    # 检查相机类型是否在cameras_type中
                    if lidar_name in lidar_type:
                        lidar_idx = lidar_type[lidar_name]
                        # 获取lidar路径
                        lidar_path = lidar_data.get('aws_path', '')
                        if not lidar_path or not os.path.exists(lidar_path):
                            target_dir = os.path.basename(args.input)
                            # 找到目标目录在路径中的位置
                            target_index = lidar_path.find(target_dir)
                            if target_index != -1:
                                # 提取从目标目录开始的相对路径
                                relative_path = lidar_path[target_index:]
                                # 构建新路径
                                lidar_data['aws_path'] = os.path.join(os.path.dirname(args.input), relative_path)
                                lidar_path = lidar_data['aws_path']

                            if 'extrinsic' in lidar_data:
                                # note: 此处lidar的extrinsic为lidar2ego！
                                lidar_data['extrinsic'] = args.addtional_extrin[lidar_name]['extrinsic_matrix']
                    else:
                        print(f"lidar类型 {lidar_name} 未在 lidar_type 中定义")

            if 'sensors' in info and 'cams' in info['sensors']:
                    cams = info['sensors']['cams']
                    for cam_name, cam_data in cams.items():
                        # 检查相机类型是否在cameras_type中
                        if cam_name in cameras_type:
                            cam_idx = cameras_type[cam_name]
                            # 提取并保存intrinsic数据
                            if 'cam_intrinsic' in cam_data:
                                cam_data['cam_intrinsic'] = args.addtional_extrin[cam_name]['K']
                            # 提取并保存extrinsic数据
                            if 'extrinsic' in cam_data:
                                cam_data['extrinsic'] = args.addtional_extrin[cam_name]['T']
                            # if 'cam_dist' in cam_data:
                            #     cam_data['cam_dist'] = args.addtional_extrin[cam_name]['D']
                        else:
                            print(f"相机类型 {cam_name} 未在 cameras_type 中定义")
        return info

args = argment_class()


def load_pkl(pkl_file):
    import pickle
    with open(pkl_file, 'rb') as f:
        data = pickle.load(f)
    return data


class NumpyJSONEncoder(json.JSONEncoder):
    """自定义JSON编码器，自动处理所有NumPy类型"""
    def default(self, obj):
        # 处理NumPy数组
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        # 处理NumPy整数（np.int8/np.int16/np.int32/np.int64）
        elif isinstance(obj, np.integer):
            return int(obj)
        # 处理NumPy浮点数（np.float16/np.float32/np.float64）
        elif isinstance(obj, np.floating):
            return float(obj)
        # 处理NumPy布尔值
        elif isinstance(obj, np.bool_):
            return bool(obj)
        # 其他类型按默认方式处理
        return super().default(obj)

# 封装保存函数（可直接复用）
def dict_to_json_file(data, file_path, indent=4):
    """保存含NumPy类型的字典为JSON文件"""
    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            # 关键：指定cls=NumpyJSONEncoder
            json.dump(
                data,
                f,
                cls=NumpyJSONEncoder,
                indent=indent,
                ensure_ascii=False
            )
        print(f"成功保存到 {file_path}")
    except Exception as e:
        print(f"保存失败：{e}")


def load_pkl(pkl_file):
    import pickle
    with open(pkl_file, 'rb') as f:
        data = pickle.load(f)
    return data


def tensor_pcd_to_geometry_pcd(tensor_pcd):
    """
    将 o3d.t.geometry.PointCloud 转换为 o3d.geometry.PointCloud
    参数：
        tensor_pcd: o3d.t.geometry.PointCloud - 张量型点云
    返回：
        geo_pcd: o3d.geometry.PointCloud - 普通几何点云（保留XYZ和自定义字段）
    """
    # 1. 初始化普通点云对象
    geo_pcd = o3d.geometry.PointCloud()

    # 2. 转换XYZ坐标（核心）：Tensor → numpy
    # 提取张量型点云的XYZ（torch.Tensor），转为numpy数组
    points_tensor = tensor_pcd.point.positions  # shape: (N, 3), torch.Tensor
    points_np = points_tensor.cpu().numpy()  # 转到CPU并转为numpy
    geo_pcd.points = o3d.utility.Vector3dVector(points_np)

    # 3. 转换自定义字段（如intensity、timestamp，可选）
    pcd_attribute = {}
    for attr_name in dir(tensor_pcd.point):
        if attr_name == "positions":  # positions已处理为XYZ，跳过
            continue

        # 提取属性张量并转为numpy
        attr_tensor = tensor_pcd.point[attr_name]
        attr_np = attr_tensor.cpu().numpy()

        pcd_attribute[attr_name] = attr_np[:,0]

    return geo_pcd, pcd_attribute


if __name__ == "__main__":
    import json
    # # # # # test region
    import open3d as o3d
    from ysutils.util_open3d import gen_cam_frust
    import open3d as o3d
    # # extrins
    # # ego_poses
    # # ego_poses_scams
    test_perception_lidars = []
    test_reproj_lidars = []
    intrins = []
    extrins = []
    sensor_poses = []
    distort = []

    ego_poses = []
    sensor2egos = []
    test_frame = args.test_frame

    source_file = os.path.join(args.input, args.bev_folder)
    bev_jsons = glob.glob(os.path.join(source_file, '*.json'))
    bev_jsons.sort()

    # 2. 生成timestamps.json
    timestamps_streetgs = {'FRAME':{}}
    timestamps = []
    for idx, bev_file in enumerate(bev_jsons):
        # info = json.load(open(bev_file, 'r'))
        info = args.load_json(bev_file)
        # 生成FRAME名称
        frame_name = f"{idx:06d}"
        if idx not in test_frame:
            continue
        # 获取FRAME名称
        # 提取并保存ego2global_transformation_matrix数据
        if 'ego2global_transformation_matrix' in info:
            ego2global_transformation_matrix = info['ego2global_transformation_matrix']
            # 确保ego_pose是numpy数组
            ego2global_transformation_matrix_np = np.array(ego2global_transformation_matrix)
            # 保存到ego_pose文件夹
            ego_poses.append(ego2global_transformation_matrix_np)

        # 处理并保存lidar数据
        # lidar depth & lidar global
        frame_lidar_points = o3d.geometry.PointCloud() #原始文件均为lidar各自坐标系下的点云
        frame_lidar_intensity= np.array([])

        if 'sensors' in info and 'lidar' in info['sensors']:
            lidars = info['sensors']['lidar']
            for lidar_name, lidar_data in lidars.items():
                # 检查相机类型是否在cameras_type中
                if lidar_name in lidar_type:
                    lidar_idx = lidar_type[lidar_name]
                    # 获取lidar路径
                    lidar_path = lidar_data.get('aws_path', '')
                    if not lidar_path or not os.path.exists(lidar_path):
                        target_dir = os.path.basename(args.input)
                        # 找到目标目录在路径中的位置
                        target_index = lidar_path.find(target_dir)
                        if target_index != -1:
                            # 提取从目标目录开始的相对路径
                            relative_path = lidar_path[target_index:]
                            # 构建新路径
                            lidar_data['aws_path'] = os.path.join(os.path.dirname(args.input), relative_path)
                            lidar_path = lidar_data['aws_path']

                    if 0 not in USE_LIDAR_TYPE:
                        if lidar_type[lidar_name] in USE_LIDAR_TYPE:

                            lidar_points, lidar_attr = tensor_pcd_to_geometry_pcd(o3d.t.io.read_point_cloud(lidar_path))
                            if 'extrinsic' in lidar_data:
                                # note: 此处lidar的extrinsic为lidar2ego！
                                lidar_points_vehicle = np.array(lidar_points.points)
                                lidar_points_vehicle = np.concatenate(
                                    [lidar_points_vehicle,
                                    np.ones_like(lidar_points_vehicle[..., :1])], axis=-1
                                )
                                lidar_points_vehicle = lidar_data['extrinsic'] @ lidar_points_vehicle.T
                                lidar_points.points = o3d.utility.Vector3dVector(lidar_points_vehicle[:3, :].T)
                            
                            # test_perception_lidars.append(lidar_points)
                            frame_lidar_points = frame_lidar_points + lidar_points
                            frame_lidar_intensity = np.concatenate([frame_lidar_intensity, lidar_attr['intensity']])
                            # # o3d.visualization.draw_geometries([frame_lidar_points])

                else:
                    print(f"lidar类型 {lidar_name} 未在 lidar_type 中定义")
            # lidar_perception = o3d.io.read_point_cloud(lidars['perception']['data_path'])

            if 0 not in USE_LIDAR_TYPE:
                lidar_perception = frame_lidar_points
                lidar_perception_intensity = frame_lidar_intensity
            else:
                lidar_perception, lidar_perception_attr = tensor_pcd_to_geometry_pcd(o3d.t.io.read_point_cloud(lidars['perception']['aws_path']))
                frame_lidar_intensity = lidar_perception_attr['intensity']
            pcd = o3d.geometry.PointCloud()
            pcd.points = lidar_perception.points
            test_perception_lidars.append(pcd)

        if 'sensors' in info and 'cams' in info['sensors']:
                cams = info['sensors']['cams']
                for cam_name, cam_data in cams.items():
                    print(f"处理帧 {frame_name}, 处理相机 {cam_name}", end='\r', flush=True)
                    # 检查相机类型是否在cameras_type中
                    if cam_name in cameras_type:
                        cam_idx = cameras_type[cam_name]
                        # print(f'cam_idx: {cam_idx}, cam_name: {cam_name}')
                        if cam_idx not in [0,1,2,3,4,9,10]:
                            continue
                        cam_h,cam_w = image_heights[cam_idx],image_widths[cam_idx]
                        # 提取并保存intrinsic数据
                        if 'cam_intrinsic' in cam_data:
                            intrinsic = cam_data['cam_intrinsic']
                            # if args.downsample:
                            #     dscale = downsample_factors[cam_idx]
                            #     intrinsic = np.array(intrinsic)
                            #     intrinsic[:2, :] = intrinsic[:2, :] / dscale
                            # 确保intrinsic是numpy数组
                            intrinsic_np = np.array(intrinsic)
                            # 保存到intrinsics文件夹
                            intrins.append([cam_name,intrinsic_np])
                            # print(f"保存intrinsic: {intrinsic_path}")

                        # 提取并保存extrinsic数据
                        if 'extrinsic' in cam_data:
                            extrinsic = cam_data['extrinsic']
                            # 确保extrinsic是numpy数组
                            extrinsic_np = np.array(extrinsic)
                            # 保存到extrinsics文件夹
                            # print(f"保存extrinsic: {extrinsic_path}")
                            extrins.append(extrinsic_np)

                        # 提取并保存ego_pose_cam数据（由translation和rotation组成）
                        if 'cam_dist' in cam_data:
                            distort.append([cam_name,cam_data['cam_dist']])
                        
                        # 创建4x4变换矩阵
                        ego2sensor = extrinsic_np  
                        senser2ego = np.linalg.pinv(ego2sensor)
                        sensor2egos.append(senser2ego)
                        senser_pose = ego2global_transformation_matrix_np @ senser2ego
                        
                        # 保存到ego_pose文件夹
                        sensor_poses.append(senser_pose)


                        # 处理lidar投影数据
                        # 获取lidar点云数据
                        if cam_idx in [0,1,2,3,4,9,10]:
                            points_ego = np.array(lidar_perception.points)
                            # 添加齐次坐标
                            points_ego_homogeneous = np.concatenate(
                                [points_ego,
                                np.ones_like(points_ego[..., :1])], axis=-1
                            )
                            # 1. lidar坐标系 → ego坐标系（使用lidar的extrinsic: lidar2ego）lidar perception已完成转换
                            # 2. ego坐标系 → 相机坐标系（使用相机的extrinsic的逆: ego2cam → cam2ego）
                            points_cam = extrinsic_np @ points_ego_homogeneous.T
                            # 3. 相机坐标系 → 图像平面（使用相机的intrinsic）
                            points_image = intrinsic_np @ points_cam[:3, :]
                            # 归一化图像坐标
                            points_image_normalized = points_image / points_image[2, :]
                            # 过滤掉在相机后方的点（z<=0）
                            valid_points = points_cam[2, :] > 0
                            update_color_index = np.where(valid_points)[0]
                            # 进一步筛选在图像范围内的点
                            if valid_points.any():
                                # 获取有效的图像坐标
                                points_image_valid = points_image_normalized[:, valid_points]
                                depth = points_image[2,valid_points]
                                points_intensity = frame_lidar_intensity[valid_points]
                                points_ego = points_ego[valid_points,:]
                                # 筛选在图像边界内的点（x: 0~cam_w, y: 0~cam_h）
                                within_bounds = (
                                        (points_image_valid[0, :] >= 0) &
                                        (points_image_valid[0, :] < cam_w) &
                                        (points_image_valid[1, :] >= 0) &
                                        (points_image_valid[1, :] < cam_h)
                                )

                                # 最终有效的点
                                points_image_final = points_image_valid[:, within_bounds]
                                depth = depth[within_bounds]
                                points_intensity = points_intensity[within_bounds]
                                update_color_index = update_color_index[within_bounds]
                                # 这里可以使用points_image_final进行后续处理，如可视化或保存
                                # print(f"相机 {cam_name} 投影后的有效点数量: {points_image_final.shape[1]}")
                            else:

                                # points_image_final = np.array([[], []])
                                # print(f"相机 {cam_name} 没有有效的投影点")
                                # raise ValueError(f"相机 {cam_name} 没有有效的投影点")
                                print(f"相机 {cam_name} 没有有效的投影点")
                                continue
                            # 根据点云投影生成mask
                            # 创建一个大小为(cam_h, cam_w)的空白mask
                            mask = np.zeros((cam_h, cam_w), dtype=float)
                            intensity_map = np.zeros((cam_h, cam_w), dtype=np.uint8)
                            # 将投影点的位置标记为1
                            if points_image_final.shape[1] > 0:
                                # 获取点的坐标并转换为整数
                                x_coords = np.round(points_image_final[0, :]).astype(int)
                                y_coords = np.round(points_image_final[1, :]).astype(int)

                                # 确保坐标在边界内
                                x_coords = np.clip(x_coords, 0, cam_w - 1)
                                y_coords = np.clip(y_coords, 0, cam_h - 1)

                                # 在mask上标记点
                                # 生成三元组(x, y, depth)的数组
                                coords_depth = np.array(list(zip(x_coords, y_coords, depth,points_intensity)),
                                                        dtype=[('x', int), ('y', int), ('depth', float), ('intensity', float)])

                                # 先按x, y排序，再按depth排序，确保相同坐标中深度最小的在前面
                                sorted_indices = np.lexsort((coords_depth['depth'], coords_depth['y'], coords_depth['x']))
                                coords_depth_sorted = coords_depth[sorted_indices]

                                # 使用np.unique获取唯一坐标，保留第一个出现的（即深度最小的）
                                _, unique_indices = np.unique(
                                    coords_depth_sorted[['x', 'y']],
                                    axis=0,
                                    return_index=True
                                )

                                unique_coords_data = coords_depth_sorted[unique_indices]
                                if len(unique_coords_data) > 0:
                                    x_coords_unique = unique_coords_data['x']
                                    y_coords_unique = unique_coords_data['y']
                                    depth_unique = unique_coords_data['depth']
                                    intensity_unique = unique_coords_data['intensity']

                                    # 在mask上标记点
                                    mask[y_coords_unique, x_coords_unique] = depth_unique
                                    intensity_map[y_coords_unique, x_coords_unique] = np.asarray(intensity_unique,dtype=np.uint8)
                                    v_indices, u_indices = np.where(mask)
                                    value = mask[v_indices, u_indices]
                                    assert np.any(v_indices != y_coords_unique), f"v_indices和y_coords_unique不一致"
                                    assert np.any(u_indices != x_coords_unique), f"u_indices和x_coords_unique不一致"

                                    # 可以选择保存mask
                                    # assert mask.sum() == depth_unique.shape[0], f"mask和depth数量不一致"
                                    mask_obj = np.array({'mask': mask>0, 'value': value}, dtype=object)
                                    mask_path = os.path.join(args.output, 'lidar_depth', f"{frame_name}_{cam_idx:02d}.npy")
                                    np.save(mask_path, mask_obj)
                                    cv2.imwrite(os.path.join(args.output, 'intensity', f"{frame_name}_{cam_idx:02d}.png"), intensity_map)



    color_flag = False
    new_lidars = []
    pcd_all = o3d.geometry.PointCloud()
    red_flag = True
    for i in range(len(test_perception_lidars)):
        lidar_points_vehicle = np.array(test_perception_lidars[i].points)
        lidar_points_vehicle = np.concatenate(
            [lidar_points_vehicle,
             np.ones_like(lidar_points_vehicle[..., :1])], axis=-1
        )
        lidar_points_vehicle  = ego_poses[i] @ lidar_points_vehicle.T
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(lidar_points_vehicle[:3, :].T)
        if color_flag:
            if red_flag:
                pcd.paint_uniform_color([1, 0, 0])
                red_flag = not red_flag
            else:
                pcd.paint_uniform_color([0, 0, 1])
                red_flag = not red_flag
        pcd_all += pcd
        new_lidars.append(pcd)
    
    o3d.visualization.draw_geometries(new_lidars)
    # o3d.io.write_point_cloud(os.path.join(args.output, 'lidar_perception_global50.ply'), pcd_all)
    from ysutils.util_open3d import gen_cam_frust
    cams_frusts = gen_cam_frust(sensor_poses,scale=0.05)
    o3d.visualization.draw_geometries(cams_frusts[:14])
    o3d.visualization.draw_geometries([pcd_all]+cams_frusts)


    mapid = {v: k for k, v in cameras_type.items()}
    select_cam_id = 9
    select_cam_name = mapid[select_cam_id]
    select_distort = None
    select_intrin = None
    for p in distort:
        if p[0] == select_cam_name:
            select_distort = p[1]
            break
    for p in intrins:
        if p[0] == select_cam_name:
            select_intrin = p[1]
            break

    lidar_fs = glob.glob(os.path.join(args.output, 'lidar_depth', f"*_{select_cam_id:02d}.npy"))
    lidar_fs.sort()
    all_img_fs = glob.glob(os.path.join(args.input, mapid[select_cam_id], f"*"))
    all_img_fs.sort()
    img_fs = [all_img_fs[int(os.path.basename(f).split('_')[0])] for f in lidar_fs]

    for lidar_f,img_f in zip(lidar_fs,img_fs):
        lidar = np.load(lidar_f,allow_pickle=True).item()
        undistort_img = cv2.imread(img_f)
        img = undistort_img
        # img = undistort_auto(undistort_img, select_intrin, select_distort)

        mask = lidar['mask']
        depth = lidar['value']
        # 获取图像尺寸
        h, w = img.shape[:2]
        # 创建深度图
        depth_map = np.zeros((h, w), dtype=np.float32)
        # 获取mask中为True的坐标
        y_coords, x_coords = np.where(mask)
        # 确保depth和坐标数量匹配
        if len(depth) == len(x_coords):
            # 将depth值填充到深度图
            # 将depth值填充到深度图，每个点扩展为5x5区域
            for i, (x, y, d) in enumerate(zip(x_coords, y_coords, depth)):
                # 计算5x5区域的边界
                x_min = max(0, x - 2)
                x_max = min(w - 1, x + 2)
                y_min = max(0, y - 2)
                y_max = min(h - 1, y + 2)

                # 填充5x5区域
                depth_map[y_min:y_max + 1, x_min:x_max + 1] = d

            # 过滤掉无效的深度值
            valid_depth = depth_map > 0
            if np.any(valid_depth):
                # 对深度值进行归一化
                min_depth = np.min(depth[depth > 0])
                max_depth = np.max(depth)
                # 归一化到0-255范围
                depth_normalized = (depth_map - min_depth) / (max_depth - min_depth + 1e-6)
                depth_normalized = (depth_normalized * 255).astype(np.uint8)
                # 应用colormap
                depth_color = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_PLASMA)
                # 创建掩码，只在有深度值的区域应用颜色
                mask_3channel = np.repeat((depth_map>0)[:, :, np.newaxis], 3, axis=2)
                # 融合深度图到原始图像
                img_with_depth = img.copy()
                img_with_depth[mask_3channel] = depth_color[mask_3channel]
                # img_with_depth = cv2.cvtColor(img_with_depth, cv2.COLOR_BGR2RGB)
                # 保存结果
                output_path = os.path.join(args.output, 'lidar_depth', f"{select_cam_id:02d}_"+ os.path.basename(img_f))
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                cv2.imwrite(output_path, img_with_depth)

                print(f"保存带深度的图像: {output_path}\r",flush=True)
            else:
                print(f"没有有效的深度值: {lidar_f}")
        else:
            print(f"深度值数量与掩码坐标数量不匹配: {lidar_f}")


