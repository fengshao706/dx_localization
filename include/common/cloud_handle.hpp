//
// Created by root on 2026/12/7.
//

#ifndef DX_LOCALIZATION_CLOUD_HANDLE_HPP
#define DX_LOCALIZATION_CLOUD_HANDLE_HPP
#include <pcl/point_cloud.h>

class CloudHandle {
public:
  /**@brief 构造不持有几何的空句柄
   * **/
  CloudHandle() = default;

  /**@brief 创建可读取几何的句柄
   * **/
  explicit CloudHandle(pcl::PointCloud<pcl::PointXYZI>::ConstPtr resident) : resident_(std::move(resident)) {}

  /**@brief 获取拥有所有权的只读点云指针
   * **/
  pcl::PointCloud<pcl::PointXYZI>::ConstPtr load() const
  {
    return resident_ ? resident_ : pcl::PointCloud<pcl::PointXYZI>::ConstPtr{};
  }

  /**@brief 获取点云帧点数量
   * **/
  std::size_t pointCount() const
  {
    return resident_ ? resident_->size() : 0;
  }

  /**@brief 检查句柄是否持有常驻点云或已验收的磁盘后备
   * **/
  explicit operator bool() const
  {
    return resident_ != nullptr;
  }

private:
  friend class CloudStorage;
  pcl::PointCloud<pcl::PointXYZI>::ConstPtr resident_;
  std::size_t index_ = 0;
};

#endif //DX_LOCALIZATION_CLOUD_HANDLE_HPP
