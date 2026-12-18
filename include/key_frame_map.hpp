//
// Created by wjr on 2026/12/5.
//

#ifndef DX_LOCALIZATION_KEY_FRAME_MAP_HPP
#define DX_LOCALIZATION_KEY_FRAME_MAP_HPP

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>
#include <Eigen/Geometry>
#include <Scancontext/nanoflann.hpp>
#include "common/types.hpp"
#include "common/config_server.hpp"
#include "common/tools.hpp"
#include "common/cloud_handle.hpp"

namespace dx_localization
{
  class KeyFrameMap
  {
  public:
    KeyFrameMap(ConfigServer &config_server) : config_server_(config_server)
    {
      min_adjacent_frame_time_interval_ = config_server_.get<double>("key_frame/min_adjacent_frame_time_interval", 0.2);
      max_adjacent_frame_time_interval_ = config_server_.get<double>("key_frame/max_adjacent_frame_time_interval", 3.0);
      distance_threshold_ = config_server_.get<double>("key_frame/distance_threshold", 1.0);
      rotation_threshold_ = config_server_.get<double>("key_frame/rotation_threshold", 0.3);
    }

    /**@brief 清除运行时关键帧和空间索引
     * **/
    void clear()
    {
      std::lock_guard<std::mutex> lock(mutex_);
      keyframes_.clear();
      first_index_ = 0;
      next_index_ = 0;
      changedLocked();
    }

    /**@brief 查询运行时关键帧是否为空
     * **/
    [[nodiscard]] bool empty() const {
      std::lock_guard<std::mutex> lock(mutex_);
      return keyframes_.empty();
    }

    /**@brief 查询运行时关键帧的大小
     * **/
    [[nodiscard]] std::size_t size() const {
      std::lock_guard<std::mutex> lock(mutex_);
      return keyframes_.size();
    }

    /**@brief 返回当前保留的全部关键帧索引
     * **/
    [[nodiscard]] std::vector<int> indices() const {
      std::lock_guard<std::mutex> lock(mutex_);
      std::vector<int> result;
      result.reserve(keyframes_.size());
      for (const auto& keyframe : keyframes_) {
        result.push_back(keyframe.index);
      }
      return result;
    }

    /**@brief 返回当前运行时关键帧版本号
     * **/
    std::uint64_t revision() const {
      std::lock_guard<std::mutex> lock(mutex_);
      return revision_;
    }

    /**@brief 判定是否允许从前端帧中创建关键帧
     * **/
    bool shouldCreateKeyframe(const FrontendFrame& frame) const {
      std::lock_guard<std::mutex> lock(mutex_);
      if (keyframes_.empty()) {
        return true;
      }
      if (frame.epoch != keyframes_.back().epoch) {
        return true;
      }

      const double dt = frame.timestamp.toSec() - keyframes_.back().timestamp;
      if (min_adjacent_frame_time_interval_ > 0.0 && dt < min_adjacent_frame_time_interval_) {
        return false;
      }

      const Eigen::Matrix4d last_pose = keyframes_.back().odom_pose;
      const Eigen::Matrix4d curr_pose = poseToMatrix(frame.odometry.pose.pose);
      const Eigen::Vector3d last_t = last_pose.block<3, 1>(0, 3);
      const Eigen::Vector3d curr_t = curr_pose.block<3, 1>(0, 3);
      if (distance_threshold_ > 0.0 && (curr_t - last_t).norm() >= distance_threshold_) {
        return true;
      }

      const Eigen::Quaterniond last_q(last_pose.block<3, 3>(0, 0));
      const Eigen::Quaterniond curr_q(curr_pose.block<3, 3>(0, 0));
      const Eigen::Quaterniond relative_q = last_q.conjugate() * curr_q;
      const double angle = 2.0 * std::acos(std::max(-1.0, std::min(1.0, std::abs(relative_q.w()))));
      if (rotation_threshold_ > 0.0 && angle >= rotation_threshold_) {
        return true;
      }

      return max_adjacent_frame_time_interval_ > 0.0 && dt >= max_adjacent_frame_time_interval_;
    }

    /**@brief 插入关键帧
     *@return 新关键帧索引；-1 参数非法；-2 尚无锚点
     * **/
    int insert(const FrontendFrame& frame)
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (keyframes_.empty())
      {
        return -2;
      }
      const Keyframe& prev = keyframes_.back();
      const Eigen::Matrix4d odom = poseToMatrix(frame.odometry.pose.pose);
      if (!odom.allFinite())
      {
        return -1;
      }
      const Eigen::Matrix4d initial_map_pose = prev.optimized_pose * (prev.odom_pose.inverse() * odom); //map2body_prev * (body_prev2camera_init * camera_init2body_now)
      return insertLocked(frame, initial_map_pose);
    }

    /**@brief 插入关键帧并显式指定地图系初值（锚点/重定位）
     *@return 新关键帧索引；-1 参数非法
     * **/
    int insert(const FrontendFrame& frame, const Eigen::Matrix4d& initial_map_pose)
    {
      std::lock_guard<std::mutex> lock(mutex_);
      return insertLocked(frame, initial_map_pose);
    }

    /**@brief 查询距离给定位置最近的若干关键帧
     * **/
    std::vector<Keyframe> nearestKeyframes(const Eigen::Vector3d& position, std::size_t count,
                                           double radius) const
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (!position.allFinite())
      {
        return {};
      }
      if (!spatial_index_ || spatial_index_->revision != revision_)
      {
        spatial_index_ = std::make_shared<SpatialIndex>(keyframes_, revision_);
      }
      const std::vector<std::size_t> offsets = spatial_index_->nearest(position, count, radius);
      std::vector<Keyframe> result;
      result.reserve(offsets.size());
      for (const std::size_t offset : offsets)
      {
        if (offset < keyframes_.size())
        {
          result.push_back(keyframes_[offset]);
        }
      }
      return result;
    }

    /**@brief 按照单调图索引获取当前仍保留的关键帧
     *@param index 单调图索引
     *@param out 输出的关键帧
     * **/
    bool get(const int index, Keyframe* out) const {
      std::lock_guard<std::mutex> lock(mutex_);
      if (out == nullptr || index < first_index_ || index >= next_index_) {
        return false;
      }
      const std::size_t offset = static_cast<std::size_t>(index - first_index_);
      if (offset >= keyframes_.size() || keyframes_[offset].index != index) {
        return false;
      }
      *out = keyframes_[offset];
      return true;
    }

    /**@brief 获取最新关键帧
     * **/
    bool getLatest(Keyframe* out) const {
      std::lock_guard<std::mutex> lock(mutex_);
      if (keyframes_.empty())
        return false;
      *out =  keyframes_.back();
      return true;
    }

    /**@brief 裁剪旧记录，保留最新指定数量的关键帧
     * **/
    void retainLatest(const std::size_t max_count) {
      std::lock_guard<std::mutex> lock(mutex_);
      if (keyframes_.size() <= max_count) {
        return;
      }
      changedLocked();
      if (max_count == 0U) {
        keyframes_.clear();
        first_index_ = next_index_;
        return;
      }
      keyframes_.erase(keyframes_.begin(), keyframes_.end() - static_cast<std::ptrdiff_t>(max_count));
      first_index_ = keyframes_.front().index;
    }

    /**@brief 更新位姿图序列，将所有历史位姿更改为优化后位姿
     * **/
    void updateOptimizedPoses(const std::vector<std::pair<int, Eigen::Matrix4d>>& poses) {
      std::lock_guard<std::mutex> lock(mutex_);
      bool changed = false;
      for (const auto& [index, pose] : poses) {
        if (index < first_index_ || index >= next_index_ || !pose.allFinite()) {
          continue;
        }
        const std::size_t offset = static_cast<std::size_t>(index - first_index_);
        if (offset < keyframes_.size() && keyframes_[offset].index == index) {
          changed = changed || !keyframes_[offset].optimized_pose.isApprox(pose, 1.0e-6);
          keyframes_[offset].optimized_pose = pose;
        }
      }
      if (changed)
        changedLocked();
    }

    /**@brief 根据传入的位姿，数量，搜索半径获取k近邻位姿
     *@param position 位姿
     *@param count 指定的数量
     *@param radius 搜索半径
     *@return keyframe的数组下标数组
     * **/
    std::vector<int> nearestKeyframeIndices(const Eigen::Vector3d& position,
                                                     std::size_t count, double radius) const {
      const auto index = spatialIndex(); //获取kdtree索引
      const auto selected = index->nearest(position, count, radius);
      std::vector<int> result;
      result.reserve(selected.size());
      for (auto offset : selected)
        result.push_back(index->frames[offset].index);
      return result;
    }

    /**@brief 以center_index点云为中心，将k近邻点云合并成一张点云
     *@param center_index 关键帧逻辑索引
     *@param count k近邻数量
     *@param radius 搜索半径
     *@param exclude_index 需要排除的关键帧索引（例如当前帧自身），-1 表示不排除
     *@return 合并后的点云
     * **/
    pcl::PointCloud<pcl::PointXYZI>::Ptr buildSpatialSubmap(int center_index, std::size_t count,
                                           double radius, int exclude_index = -1,
                                           Eigen::Matrix4d* center_pose_out = nullptr) const {
      if (center_pose_out)
        *center_pose_out = Eigen::Matrix4d::Identity();
      const auto index = spatialIndex();
      const auto center =
          std::lower_bound(index->frames.begin(), index->frames.end(), center_index,
                           [](const Keyframe& frame, int value) { return frame.index < value; });
      if (center == index->frames.end() || center->index != center_index)
        return pcl::PointCloud<pcl::PointXYZI>::Ptr(new pcl::PointCloud<pcl::PointXYZI>);
      if (center_pose_out)
        *center_pose_out = center->optimized_pose;
      const auto center_offset = static_cast<std::size_t>(center - index->frames.begin());
      auto selected = index->nearest(center->optimized_pose.block<3, 1>(0, 3),
                                     std::max<std::size_t>(1, count), radius);
      if (exclude_index >= 0) {
        selected.erase(std::remove_if(selected.begin(), selected.end(),
                                      [&](std::size_t offset) { return index->frames[offset].index == exclude_index; }),
                       selected.end());
      }
      if (std::find(selected.begin(), selected.end(), center_offset) == selected.end()) { //找不到中心关键帧时，将距离最远的那一帧弹出，然后将中心关键帧加入
        if (selected.size() >= std::max<std::size_t>(1, count))
          selected.pop_back();
        selected.push_back(center_offset);
      }
      const Eigen::Matrix4f inverse = center->optimized_pose.inverse().cast<float>();
      pcl::PointCloud<pcl::PointXYZI>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZI>);
      std::size_t points = 0;
      for (auto offset : selected)
        points += index->frames[offset].cloud.pointCount();
      cloud->reserve(points);
      for (auto offset : selected) {
        const auto& frame = index->frames[offset];
        const auto local = frame.cloud.load();
        if (!local || local->empty())
          continue;
        pcl::PointCloud<pcl::PointXYZI> transformed;
        const Eigen::Matrix4f transform = inverse * frame.optimized_pose.cast<float>();
        pcl::transformPointCloud(*local, transformed, transform);
        *cloud += transformed;
      }
      return cloud;
    }
  private:
    static Eigen::Matrix4d poseToMatrix(const geometry_msgs::Pose& pose)
    {
      Eigen::Quaterniond rotation(pose.orientation.w, pose.orientation.x, pose.orientation.y, pose.orientation.z);
      rotation.normalize();

      Eigen::Matrix4d matrix = Eigen::Matrix4d::Identity();
      matrix.block<3, 3>(0, 0) = rotation.toRotationMatrix();
      matrix.block<3, 1>(0, 3) = Eigen::Vector3d(pose.position.x, pose.position.y, pose.position.z);
      return matrix;
    }

    /**@brief 在调用方已持锁的情况下，将一帧前端帧和一个地图系初值经过校验后加入到keyframes_中
     *@param frame 前端帧
     *@param initial_map_pose 地图系初值
     * **/
    int insertLocked(const FrontendFrame& frame, const Eigen::Matrix4d& initial_map_pose)
    {
      if (!initial_map_pose.allFinite() || !std::isfinite(frame.timestamp.toSec()))
      {
        return -1;
      }
      if (!keyframes_.empty())
      {
        const Keyframe& last = keyframes_.back();
        if (last.epoch != frame.epoch || frame.timestamp.toSec() <= last.timestamp)
        {
          return -1;
        }
      }
      const Eigen::Matrix4d odom = poseToMatrix(frame.odometry.pose.pose);
      if (!odom.allFinite())
      {
        return -1;
      }

      Keyframe keyframe;
      keyframe.index = next_index_++;
      keyframe.epoch = frame.epoch;
      keyframe.timestamp = frame.timestamp.toSec();
      keyframe.odom_pose = odom;
      keyframe.optimized_pose = initial_map_pose;
      keyframe.cloud = CloudHandle(frame.cloud_ptr);
      keyframes_.push_back(keyframe);
      first_index_ = keyframes_.front().index;
      changedLocked();
      return keyframe.index;
    }

    void changedLocked() {
      revision_ = next_revision_.fetch_add(1);
      spatial_index_.reset(); //销毁kdtree索引
    }

    struct SpatialIndex
    {
      struct View
      {
        const std::vector<Keyframe>& frames;
        std::vector<std::size_t> offsets;

        [[nodiscard]]std::size_t kdtree_get_point_count() const { return offsets.size(); }

        [[nodiscard]]double kdtree_get_pt(std::size_t i, std::size_t axis) const
        {
          return frames[offsets[i]].optimized_pose(axis, 3);
        }

        //通知空间索引自行计算包围盒。
        template <class Box>
        bool kdtree_get_bbox(Box&) const
        {
          return false;
        }
      };

      using Tree = nanoflann::KDTreeSingleIndexAdaptor<nanoflann::L2_Simple_Adaptor<double, View>,
                                                       View, 3, std::size_t>;
      std::vector<Keyframe> frames;
      std::uint64_t revision;
      View view;
      std::unique_ptr<Tree> tree;
      // 冻结关键帧与版本，并为有限优化位置建立只读空间索引。
      SpatialIndex(std::vector<Keyframe> input, std::uint64_t version)
        : frames(std::move(input)), revision(version), view{frames, {}}
      {
        for (std::size_t i = 0; i < frames.size(); ++i)
        {
          if (frames[i].optimized_pose.block<3, 1>(0, 3).allFinite())
            view.offsets.push_back(i);
        }
        if (!view.offsets.empty())
        {
          tree = std::make_unique<Tree>(3, view, nanoflann::KDTreeSingleIndexAdaptorParams(10));
          tree->buildIndex();
        }
      }

      /// 检索满足数量及半径限制的近邻，并按真实距离和索引稳定排序。
      [[nodiscard]] std::vector<std::size_t> nearest(const Eigen::Vector3d& p, std::size_t count,
                                                     double radius) const
      {
        if (!tree || !p.allFinite())
          return {};
        double bound = radius > 0 ? radius * radius : std::numeric_limits<double>::infinity();
        // 先用最近邻查询收紧搜索界限，再保留边界上的等距候选。
        if (count > 0 && count < view.offsets.size())
        {
          std::vector<std::size_t> indices(count);
          std::vector<double> distances(count);
          const auto found = tree->knnSearch(p.data(), count, indices.data(), distances.data());
          if (found)
            bound = std::min(bound, distances[found - 1]);
        }
        std::vector<std::pair<std::size_t, double>> hits;
        const double margin = std::isfinite(bound)
                                ? 64 * std::numeric_limits<double>::epsilon() *
                                std::max(1.0, bound)
                                : 0;
        tree->radiusSearch(p.data(), bound + margin, hits, nanoflann::SearchParams());
        std::vector<std::pair<double, std::size_t>> exact;
        const double radius2 =
          radius > 0 ? radius * radius : std::numeric_limits<double>::infinity();
        for (const auto& hit : hits)
        {
          const auto offset = view.offsets[hit.first];
          const double d = (frames[offset].optimized_pose.block<3, 1>(0, 3) - p).squaredNorm();
          if (std::isfinite(d) && d <= radius2)
            exact.emplace_back(d, offset);
        }
        // 以原始双精度距离和关键帧编号确定稳定顺序。
        std::sort(exact.begin(), exact.end(), [&](const auto& a, const auto& b)
        {
          return a.first != b.first
                   ? a.first < b.first
                   : frames[a.second].index < frames[b.second].index;
        });
        if (count > 0 && exact.size() > count)
          exact.resize(count);
        std::vector<std::size_t> result;
        result.reserve(exact.size());
        for (const auto& hit : exact)
          result.push_back(hit.second);
        return result;
      }
    };

    /**@brief 根据key_frames获取kdtree，若无缓存，则重新构建kdtree
     * **/
    std::shared_ptr<const SpatialIndex> spatialIndex() const {
      std::vector<Keyframe> frames;
      std::uint64_t revision;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (spatial_index_) //检查kdtree索引缓存是否存在，已存在则直接返回
          return spatial_index_;
        frames = keyframes_;
        revision = revision_;
      }
      auto index = std::make_shared<SpatialIndex>(std::move(frames), revision);
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (revision_ == revision) //检查版本是否改变，若改变，则不给spatial_index_赋值，下一次将重新构建kdtree
          spatial_index_ = index;
      }
      return index;
    }

    std::atomic<std::uint64_t> next_revision_{1};
    mutable std::mutex mutex_;
    mutable std::shared_ptr<SpatialIndex> spatial_index_;
    std::vector<Keyframe> keyframes_;
    int first_index_ = 0;
    int next_index_ = 0;
    std::uint64_t revision_ = 0; //地图版本号
    ConfigServer &config_server_;
    double min_adjacent_frame_time_interval_{};
    double max_adjacent_frame_time_interval_{};
    double distance_threshold_{};
    double rotation_threshold_{};
  };
}
#endif //DX_LOCALIZATION_KEY_FRAME_MAP_HPP
