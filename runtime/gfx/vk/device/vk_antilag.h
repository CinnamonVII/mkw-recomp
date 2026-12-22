// AMD Anti-Lag 2 for MKW (vk_antilag.c): MKW_ANTILAG=off|on (after a restart the first time), through VK_AMD_anti_lag.
// Reflex's counterpart on Radeon drivers (vk_reflex_frame.h).
#pragma once
#include <stdint.h>
#include <vulkan/vulkan.h>

#ifndef VK_AMD_anti_lag   // older Vulkan headers (the CI's Linux sysroot): the extension as the registry gives it
#define VK_AMD_anti_lag 1
#define VK_AMD_ANTI_LAG_EXTENSION_NAME "VK_AMD_anti_lag"
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ANTI_LAG_FEATURES_AMD ((VkStructureType)1000476000)
#define VK_STRUCTURE_TYPE_ANTI_LAG_DATA_AMD ((VkStructureType)1000476001)
#define VK_STRUCTURE_TYPE_ANTI_LAG_PRESENTATION_INFO_AMD ((VkStructureType)1000476002)
typedef enum VkAntiLagModeAMD {
    VK_ANTI_LAG_MODE_DRIVER_CONTROL_AMD = 0,
    VK_ANTI_LAG_MODE_ON_AMD = 1,
    VK_ANTI_LAG_MODE_OFF_AMD = 2,
    VK_ANTI_LAG_MODE_MAX_ENUM_AMD = 0x7FFFFFFF
} VkAntiLagModeAMD;
typedef enum VkAntiLagStageAMD {
    VK_ANTI_LAG_STAGE_INPUT_AMD = 0,
    VK_ANTI_LAG_STAGE_PRESENT_AMD = 1,
    VK_ANTI_LAG_STAGE_MAX_ENUM_AMD = 0x7FFFFFFF
} VkAntiLagStageAMD;
typedef struct VkPhysicalDeviceAntiLagFeaturesAMD {
    VkStructureType sType;
    void *pNext;
    VkBool32 antiLag;
} VkPhysicalDeviceAntiLagFeaturesAMD;
typedef struct VkAntiLagPresentationInfoAMD {
    VkStructureType sType;
    void *pNext;
    VkAntiLagStageAMD stage;
    uint64_t frameIndex;
} VkAntiLagPresentationInfoAMD;
typedef struct VkAntiLagDataAMD {
    VkStructureType sType;
    const void *pNext;
    VkAntiLagModeAMD mode;
    uint32_t maxFPS;
    const VkAntiLagPresentationInfoAMD *pPresentationInfo;
} VkAntiLagDataAMD;
typedef void(VKAPI_PTR *PFN_vkAntiLagUpdateAMD)(VkDevice device, const VkAntiLagDataAMD *pData);
#endif

#ifdef __cplusplus
extern "C" {
#endif

void vk_al_init(void);          // after the device (vk_ctx()->has_anti_lag says whether it was made with the extension)
int vk_al_active(void);         // 1 while AMD Anti-Lag 2 is actively governing frames
int vk_al_menu_state(void);     // the menu's note under MKW_ANTILAG: 0 none, 2 not available on this PC
void vk_al_frame_start(uint64_t id);   // game thread, before the frame update: the input stage (the driver may wait)
void vk_al_present(uint64_t id);       // present thread, right before the vkQueuePresentKHR of the game's frame id
void vk_al_shutdown(void);      // returns only after admitted driver calls leave; call before vkDestroyDevice

#ifdef __cplusplus
}
#endif
