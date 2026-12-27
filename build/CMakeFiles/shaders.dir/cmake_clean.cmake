file(REMOVE_RECURSE
  "CMakeFiles/shaders"
  "shaders/contact_shadows.comp.spv"
  "shaders/display.frag.spv"
  "shaders/fullscreen.vert.spv"
  "shaders/gbuffer.frag.spv"
  "shaders/gbuffer.vert.spv"
  "shaders/gtao.comp.spv"
  "shaders/hzb.comp.spv"
  "shaders/obb.comp.spv"
  "shaders/pbr_direct.comp.spv"
  "shaders/raytrace.comp.spv"
  "shaders/ssgi.comp.spv"
  "shaders/ssr.comp.spv"
)

# Per-language clean rules from dependency scanning.
foreach(lang )
  include(CMakeFiles/shaders.dir/cmake_clean_${lang}.cmake OPTIONAL)
endforeach()
