import cv2
import numpy as np
import os

# ===================== 配置与路径 =====================
# 确保输出文件夹存在
output_dir = "output"
os.makedirs(output_dir, exist_ok=True)

# 读取图片（灰度模式）
img1 = cv2.imread('box.png', 0)          # 模板图
img2 = cv2.imread('box_in_scene.png', 0)  # 场景图

if img1 is None or img2 is None:
    print("❌ 错误：请确保 box.png 和 box_in_scene.png 存在于当前目录！")
    exit()

# ===================== 任务1：ORB 特征检测 =====================
def orb_detect(nfeatures=1000):
    # 1. 创建ORB检测器
    orb = cv2.ORB_create(nfeatures=nfeatures)
    
    # 2. 检测关键点+计算描述子
    kp1, des1 = orb.detectAndCompute(img1, None)
    kp2, des2 = orb.detectAndCompute(img2, None)
    
    # 3. 可视化特征点（仅保存，不显示）
    img1_kp = cv2.drawKeypoints(img1, kp1, None, color=(0,255,0), flags=0)
    img2_kp = cv2.drawKeypoints(img2, kp2, None, color=(0,255,0), flags=0)
    
    cv2.imwrite(os.path.join(output_dir, 'box_keypoints.png'), img1_kp)
    cv2.imwrite(os.path.join(output_dir, 'box_in_scene_keypoints.png'), img2_kp)
    
    # 【注释掉显示窗口，避免WSL的Qt错误】
    # cv2.imshow('box 特征点', img1_kp)
    # cv2.imshow('scene 特征点', img2_kp)
    
    # 4. 输出信息
    print(f"========== 任务1：ORB特征检测(nfeatures={nfeatures}) ==========")
    print(f"box 关键点数量：{len(kp1)}")
    print(f"scene 关键点数量：{len(kp2)}")
    print(f"描述子维度：{des1.shape}")
    print("="*60)
    
    return kp1, des1, kp2, des2

# ===================== 任务2：ORB 特征匹配 =====================
def orb_match(kp1, des1, kp2, des2, topN=50):
    # 1. 创建暴力匹配器
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    
    # 2. 匹配
    matches = bf.match(des1, des2)
    
    # 3. 按距离排序
    matches = sorted(matches, key=lambda x: x.distance)
    
    # 4. 可视化前N个匹配（仅保存，不显示）
    img_match = cv2.drawMatches(img1, kp1, img2, kp2, matches[:topN], None, flags=2)
    cv2.imwrite(os.path.join(output_dir, 'orb_origin_match.png'), img_match)
    
    # 【注释掉显示窗口】
    # cv2.imshow('ORB初始匹配', img_match)
    
    # 5. 输出信息
    print(f"========== 任务2：ORB特征匹配 ==========")
    print(f"总匹配数量：{len(matches)}")
    print(f"已保存前{topN}个匹配结果")
    print("="*60)
    
    return matches

# ===================== 任务3：RANSAC 剔除误匹配 =====================
def ransac_filter(kp1, kp2, matches):
    # 1. 提取匹配点坐标
    src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1,1,2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1,1,2)
    
    # 2. 计算单应矩阵 + RANSAC
    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    matchesMask = mask.ravel().tolist()
    
    # 3. 统计内点
    inliers = sum(matchesMask)
    total = len(matches)
    inlier_ratio = inliers / total if total !=0 else 0
    
    # 4. 可视化内点匹配（仅保存，不显示）
    draw_params = dict(matchColor = (0,255,0), singlePointColor = None, matchesMask = matchesMask, flags = 2)
    img_ransac = cv2.drawMatches(img1,kp1,img2,kp2,matches,None,**draw_params)
    cv2.imwrite(os.path.join(output_dir, 'orb_ransac_match.png'), img_ransac)
    
    # 【注释掉显示窗口】
    # cv2.imshow('RANSAC内点匹配', img_ransac)
    
    # 5. 输出信息
    print(f"========== 任务3：RANSAC剔除误匹配 ==========")
    print(f"总匹配数：{total}")
    print(f"RANSAC内点数：{inliers}")
    print(f"内点比例：{inlier_ratio:.2f}")
    print("Homography 矩阵：")
    print(np.round(H, 3))
    print("="*60)
    
    return H, inliers, total, inlier_ratio

# ===================== 任务4：目标定位 =====================
def object_localization(H):
    # 1. box.png 四个角点
    h, w = img1.shape
    pts = np.float32([[0,0],[0,h-1],[w-1,h-1],[w-1,0]]).reshape(-1,1,2)
    
    # 2. 投影变换
    dst = cv2.perspectiveTransform(pts, H)
    
    # 3. 绘制边框（仅保存，不显示）
    img_scene = cv2.cvtColor(img2, cv2.COLOR_GRAY2BGR)
    img_scene = cv2.polylines(img_scene, [np.int32(dst)], True, (0,0,255), 3, cv2.LINE_AA)
    cv2.imwrite(os.path.join(output_dir, 'object_localization.png'), img_scene)
    
    # 【注释掉显示窗口】
    # cv2.imshow('目标定位结果', img_scene)
    
    print(f"========== 任务4：目标定位 ==========")
    print("已在场景图中画出目标边框，定位结果已保存！")
    print("="*60)

# ===================== 任务6：参数对比实验 =====================
def param_compare():
    nfeatures_list = [500, 1000, 2000]
    print("\n" + "="*80)
    print("                任务6：nfeatures 参数对比实验")
    print("="*80)
    print(f"{'nfeatures':<10}{'模板关键点数':<12}{'场景关键点数':<12}{'匹配数':<10}{'内点数':<10}{'内点比例':<10}{'定位成功'}")
    print("-"*80)
    
    for n in nfeatures_list:
        kp1, des1, kp2, des2 = orb_detect(n)
        matches = orb_match(kp1, des1, kp2, des2)
        H, inliers, total, ratio = ransac_filter(kp1, kp2, matches)
        success = "是" if H is not None and inliers > 10 else "否"
        print(f"{n:<10}{len(kp1):<12}{len(kp2):<12}{len(matches):<10}{inliers:<10}{ratio:.2f}{'':<6}{success}")
    print("="*80)

# ===================== 选做：SIFT 特征匹配（兼容WSL） =====================
def sift_compare():
    print("\n========== 选做任务：SIFT 特征匹配 ==========")
    try:
        # 1. SIFT检测
        sift = cv2.SIFT_create()
        kp1, des1 = sift.detectAndCompute(img1, None)
        kp2, des2 = sift.detectAndCompute(img2, None)
        
        # 2. KNN匹配 + Lowe比值
        bf = cv2.BFMatcher(cv2.NORM_L2)
        matches = bf.knnMatch(des1, des2, k=2)
        good = []
        for m,n in matches:
            if m.distance < 0.75*n.distance:
                good.append(m)
        
        # 3. RANSAC
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1,1,2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1,1,2)
        H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        inliers = sum(mask.ravel()) if mask is not None else 0
        ratio = inliers/len(good) if len(good)!=0 else 0
        success = "是" if H is not None and inliers>10 else "否"
        
        print(f"SIFT匹配数：{len(good)}，内点数：{inliers}，内点比例：{ratio:.2f}，定位：{success}")
        print("="*60)
    except Exception as e:
        print(f"SIFT运行失败：{str(e)}，请检查OpenCV版本是否支持SIFT")
        print("="*60)

# ===================== 主函数：按作业顺序执行 =====================
if __name__ == '__main__':
    print(f"所有图片将保存到文件夹：{output_dir}/")
    
    # 1. 任务1：ORB检测
    kp1, des1, kp2, des2 = orb_detect()
    
    # 2. 任务2：ORB匹配
    matches = orb_match(kp1, des1, kp2, des2)
    
    # 3. 任务3：RANSAC
    H, inliers, total, ratio = ransac_filter(kp1, kp2, matches)
    
    # 4. 任务4：定位
    object_localization(H)
    
    # 5. 任务6：参数对比
    param_compare()
    
    # 6. 选做：SIFT对比
    sift_compare()
    
    print(f"\n🎉 全部完成！所有图片已保存到文件夹：【{output_dir}/】")
    
    # 【注释掉所有窗口等待和销毁，避免WSL的Qt错误】
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()