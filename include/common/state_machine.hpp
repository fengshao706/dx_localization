//
// Created by wjr on 2026/11/27.
//

#ifndef DX_LOCALIZATION_STATE_MACHINE_HPP
#define DX_LOCALIZATION_STATE_MACHINE_HPP
#include <geometry_msgs/Pose.h>
#include "types.hpp"

namespace dx_localization
{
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
