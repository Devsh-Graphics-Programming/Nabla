import os

from conan import ConanFile
from conan.tools.cmake import CMakeToolchain, CMakeConfigDeps, CMake, cmake_layout
from conan.tools.files import copy
from conan.tools.scm import Git

class NablaConan(ConanFile):
    name = "nabla"
    required_conan_version = ">=2.32"

    settings = "os", "arch", "compiler", "build_type"

    tool_requires = (
        "cmake/[>=4.2]",
    )

    options = {
        "nsc_mode": ["package", "source"]
    }

    default_options = {
        "nsc_mode": "package"
    }

    def set_version(self):
        git = Git(self, self.recipe_folder)
        if git.is_dirty():  # it's probably fine to have uncommitted changes when just working, so no need to set_version 
            return
        url, commit = git.get_url_and_commit()
        branch = git.run("rev-parse --abbrev-ref HEAD")
        self.version = f"develop-{branch}"

    def layout(self):
        cmake_layout(self)

    def requirements(self):
        self.requires("aes/1.0")
        self.requires("argparse/[>3.0]")
        self.requires("blake3/1.8.5", options={"shared": False})
        self.requires("boost/[>=1.91.0]", options={"shared": False, "magic_autolink": True, "without_test": True, "without_cobalt": True})
        self.requires("bzip2/1.0.8", options={"shared": False})
        self.requires("cuda/13.2.1")
        self.requires("cmake-bundle-imports/1.0")
        self.requires("freetype/[>2.14.1]", options={"shared": False})
        self.requires("greg7mdp-gtl/1.2.0")
        self.requires("git-version-tracking/1.0")
        self.requires("imath/[>3.2.1]", options={"shared": False})
        self.requires("jitify/1.0")
        self.requires("libdeflate/[>=1.21]", options={"shared": False})
        self.requires("expat/[>=2.5.0]", options={"shared": False})
        self.requires("libjpeg-turbo/[>3.1.2]", options={"shared": False})
        self.requires("libpng/[>1.6.50]", options={"shared": False})
        self.requires("lz4/[>1.9.0]", options={"shared": False})
        self.requires("lzma/[>=26.05]")
        self.requires("nlohmann_json/[>3.10.4]")
        self.requires("onedpl/2022.3.0")
        self.requires("onetbb/2023.1.0", options={"shared": False, "tbbmalloc": True, "tbbproxy": True})
        self.requires("openexr/[>3.4.5]", options={"shared": False})
        self.requires("portable-file-dialogs/[>=0.1.0]")
        self.requires("renderdoc/[>=1.46]")
        self.requires("simdjson/[>1.0.0]", options={"shared": False})
        self.requires("zlib/[>=1.3.2]", options={"shared": False})

        # glm and dependencies
        self.requires("glm/[>=1.0.3]", options={"shared": False}, override=True)
        self.requires("gli/cci.20210515")

        # imgui libs (from nabla conan index)
        self.requires("imgui/1.91.8-devsh.1")

        # vulkan libs all have related dependencies
        self.requires("vulkan-headers/1.4.363.0")
        self.requires("vulkan-tools/1.4.363.0-devsh.2")
        self.requires("volk/1.4.363.0-devsh.1")
        self.requires("glslang/1.4.363.0-devsh.1", options={"shared": False})
        self.requires("shaderc/2026.4", options={"shared": False})
        self.requires("spirv-tools/1.4.363.0-devsh.1", options={"shared": False})
        self.requires("spirv-headers/1.4.363.0-devsh.1")
        self.requires("spirv-cross/1.4.363.0", options={"shared": False, "glsl": True, "reflect": True})
        self.requires("dxc/1.9.2609-devsh.3")

    def export(self):
        git = Git(self, self.recipe_folder)
        git.coordinates_to_conandata()

    def source(self):
        git = Git(self)
        git.checkout_from_conandata_coordinates()
        git.run("submodule update --init")

    def configure(self):
        # force libtiff to build against libjpeg-turbo instead of standard libjpeg (as a dependency of openexr)
        self.options["libtiff"].jpeg = "libjpeg-turbo"

    def generate(self):
        tc = CMakeToolchain(self)
        tc.user_presets_path = False
        if self.options.nsc_mode == "package":
            tc.variables["NBL_NSC_MODE"] = "PACKAGE"
        else:
            tc.variables["NBL_NSC_MODE"] = "SOURCE"
        tc.generate()

        deps = CMakeConfigDeps(self)
        deps.generate()

    def build(self):
        cmake = CMake(self)
        cmake.configure()
        cmake.build()

    def package(self):
        copy(self, "LICENSE*", src=self.source_folder, dst=os.path.join(self.package_folder, "licenses"))
        cmake = CMake(self)
        cmake.install()

        # try packaging cmake files ourselves
        copy(self, "*", src=os.path.join(self.source_folder, "cmake", "adjust"), dst=os.path.join(self.package_folder, "cmake_modules", "adjust"))
        copy(self, "*.cmake", src=os.path.join(self.source_folder, "src", "nbl", "builtin"), dst=os.path.join(self.package_folder, "cmake_modules", "builtin"))

    def package_info(self):
        self.cpp_info.set_property("cmake_file_name", "Nabla")
        self.cpp_info.filenames["cmake_find_package"] = "Nabla"
        self.cpp_info.filenames["cmake_find_package_multi"] = "Nabla"
        self.cpp_info.names["cmake_find_package"] = "Nabla"
        self.cpp_info.names["cmake_find_package_multi"] = "Nabla"

        self.cpp_info.components["Core"].set_property("cmake_target_name", "Nabla::Nabla")
        self.cpp_info.components["NSC"].set_property("cmake_target_name", "Nabla::nsc")
        self.cpp_info.components["ImGui"].set_property("cmake_target_name", "Nabla::ext::ImGUI")
        self.cpp_info.components["Cameras"].set_property("cmake_target_name", "Nabla::ext::Cameras")

        self.cpp_info.includedirs = ["include"]
        self.cpp_info.libdirs = ["lib"]
        self.cpp_info.bindirs = ["exe", "runtime"]
        self.cpp_info.builddirs = ["cmake_modules"]
