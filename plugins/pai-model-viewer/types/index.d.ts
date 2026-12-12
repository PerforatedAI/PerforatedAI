export type PAIModule = {
  id: string
  name: string
  type_name: string
  depth: number
  has_children: boolean
  trainable: boolean
  direct_param_count: number
  tree_param_count: number
  is_replaced_root: boolean
  in_replaced: boolean
  replaced_root: string | null
}

export type ConfigSummary = {
  module_ids_to_perforate: string[]
  module_ids_to_track: string[]
  module_names_to_perforate: string[]
  module_names_to_track: string[]
  block_rules: unknown[]
  modules_to_fuse: unknown[]
}

declare module 'claude-code' {
  interface PluginState {
    'pai-model-viewer': {
      modules: Shaped<PAIModule[]>
      config: Shaped<ConfigSummary | null>
      status: Shaped<string>
    }
  }
}
