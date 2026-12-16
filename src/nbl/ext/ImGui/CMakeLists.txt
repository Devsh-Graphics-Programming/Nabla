set(NBL_EXT_INTERNAL_INCLUDE_DIR "${NBL_ROOT_PATH}/include")

set(NBL_EXT_IMGUI_H
	${NBL_EXT_INTERNAL_INCLUDE_DIR}/nbl/ext/ImGui/ImGui.h
)

set(NBL_EXT_IMGUI_SRC
	"${CMAKE_CURRENT_SOURCE_DIR}/ImGui.cpp"
)

set(NBL_EXT_IMGUI_INCLUDE_SEARCH_DIRECTORIES
	$<TARGET_PROPERTY:imtestengine,INCLUDE_DIRECTORIES>
)

nbl_create_ext_library_project(
	IMGUI_UI
	"${NBL_EXT_IMGUI_H}"
	"${NBL_EXT_IMGUI_SRC}"
	"${NBL_EXT_IMGUI_EXTERNAL_INCLUDE}"
	""
    ""
)

if(NBL_IMGUI_MINIMAL)
	target_link_libraries(${LIB_NAME} PUBLIC imgui)
else()
	target_link_libraries(${LIB_NAME} PUBLIC imtestengine imguizmo)
endif()

# installed from src/nbl as the "ImGUI" component of the Nabla package
set_target_properties(${LIB_NAME} PROPERTIES EXPORT_NAME "ext::ImGUI")
add_library(Nabla::ext::ImGUI ALIAS ${LIB_NAME})

# this should be standard for all extensions
set(_ARCHIVE_ENTRY_KEY_ "ImGui/builtin/hlsl") # then each one has unique archive key
get_filename_component(_ARCHIVE_ABSOLUTE_ENTRY_PATH_ "${NBL_EXT_INTERNAL_INCLUDE_DIR}/nbl/ext" ABSOLUTE)
get_filename_component(_OUTPUT_DIRECTORY_SOURCE_ "${CMAKE_CURRENT_BINARY_DIR}/src" ABSOLUTE)
get_filename_component(_OUTPUT_DIRECTORY_HEADER_ "${CMAKE_CURRENT_BINARY_DIR}/include" ABSOLUTE)

target_compile_definitions(${LIB_NAME} PRIVATE _ARCHIVE_ABSOLUTE_ENTRY_PATH_="${_ARCHIVE_ABSOLUTE_ENTRY_PATH_}")
target_compile_definitions(${LIB_NAME} PRIVATE _ARCHIVE_ENTRY_KEY_="${_ARCHIVE_ENTRY_KEY_}")

if(NBL_EMBED_BUILTIN_RESOURCES)
	set(_BR_TARGET_ extImguibuiltinResourceData)

	# TODO: one uber shader and common.hlsl
	LIST_BUILTIN_RESOURCE(RESOURCES_TO_EMBED "common.hlsl")
	LIST_BUILTIN_RESOURCE(RESOURCES_TO_EMBED "pc.hlsl")
	LIST_BUILTIN_RESOURCE(RESOURCES_TO_EMBED "psinput.hlsl")
	LIST_BUILTIN_RESOURCE(RESOURCES_TO_EMBED "vertex.hlsl") 
	LIST_BUILTIN_RESOURCE(RESOURCES_TO_EMBED "fragment.hlsl")

	ADD_CUSTOM_BUILTIN_RESOURCES(${_BR_TARGET_} RESOURCES_TO_EMBED "${_ARCHIVE_ABSOLUTE_ENTRY_PATH_}" "${_ARCHIVE_ENTRY_KEY_}" "nbl::ext::imgui::builtin" "${_OUTPUT_DIRECTORY_HEADER_}" "${_OUTPUT_DIRECTORY_SOURCE_}")
	# only ImGui.cpp uses the archive, so compile its generated sources straight into the extension and there is no second library to install
	# (not through TARGET_OBJECTS, the Visual Studio generator resolves wrong .obj names for sources with $<CONFIG> in their path)
	get_target_property(_BR_INCLUDE_SEARCH_DIRECTORY_ ${_BR_TARGET_} BUILTIN_RESOURCES_INCLUDE_SEARCH_DIRECTORY)
	get_target_property(_BR_HEADER_DIRECTORY_ ${_BR_TARGET_} BUILTIN_RESOURCES_HEADER_DIRECTORY)
	get_target_property(_BR_SOURCE_DIRECTORY_ ${_BR_TARGET_} BUILTIN_RESOURCES_SOURCE_DIRECTORY)
	add_dependencies(${LIB_NAME} ${_BR_TARGET_}) # generate the files once, before the extension compiles
	target_sources(${LIB_NAME} PRIVATE "${_BR_SOURCE_DIRECTORY_}/builtinResourceData.cpp" "${_BR_SOURCE_DIRECTORY_}/CArchive.cpp")
	target_include_directories(${LIB_NAME} PRIVATE "${_BR_INCLUDE_SEARCH_DIRECTORY_}" "${_BR_HEADER_DIRECTORY_}")
endif()
