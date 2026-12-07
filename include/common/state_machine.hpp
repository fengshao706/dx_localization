//
// Created by wjr on 2026/11/27.
//

#ifndef DX_LOCALIZATION_STATE_MACHINE_HPP
#define DX_LOCALIZATION_STATE_MACHINE_HPP
#include <geometry_msgs/Pose.h>

namespace dx_localization
{
  enum class LocalizationStatus
  {
    Initializing, // 等待首次成功定位
    Normal, // 正常几何跟踪
    ObsDegraded, // 位姿仍可信；系统外部观测连续冲突但尚未达到 SUSPECT 阈值
    Suspect, // 位姿可疑，重定位恢复中；不重置前端
    Lost, // 定位丢失，等待独立恢复或协调重置
  };

  struct LocalizationSnapshot
  {
    LocalizationStatus previous_state{LocalizationStatus::Initializing};
    LocalizationStatus current_state{LocalizationStatus::Initializing};
    bool has_priori_map{false};
    bool has_uwb{false};
    bool enable_sc{false};
    geometry_msgs::Pose current_pose{};
    geometry_msgs::Pose recently_trusted_pose{};
    int doubtful_count{0};
    std::string reason{};
  };
}

#endif //DX_LOCALIZATION_STATE_MACHINE_HPP
