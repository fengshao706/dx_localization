//
// Created by root on 2026/12/5.
//

#ifndef DX_LOCALIZATION_TOOLS_H
#define DX_LOCALIZATION_TOOLS_H


static bool isFinitePose(const geometry_msgs::Pose& pose)
{
  return std::isfinite(pose.position.x) && std::isfinite(pose.position.y) && std::isfinite(pose.position.z) &&
         std::isfinite(pose.orientation.x) && std::isfinite(pose.orientation.y) &&
         std::isfinite(pose.orientation.z) && std::isfinite(pose.orientation.w);
}

static bool samePose(const geometry_msgs::Pose& lhs, const geometry_msgs::Pose& rhs)
{
  return lhs.position.x == rhs.position.x && lhs.position.y == rhs.position.y && lhs.position.z == rhs.position.z &&
         lhs.orientation.x == rhs.orientation.x && lhs.orientation.y == rhs.orientation.y &&
         lhs.orientation.z == rhs.orientation.z && lhs.orientation.w == rhs.orientation.w;
}

#endif //DX_LOCALIZATION_TOOLS_H
