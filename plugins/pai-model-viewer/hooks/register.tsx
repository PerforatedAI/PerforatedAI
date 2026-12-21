import { atom, read, update } from 'claude-code'
import type { PluginOptions, Register } from 'claude-code'
import type { PAIModule, ConfigSummary } from '../types'

const PANE = 'pai-model-viewer'

const modulesAtom = atom({ plugin: 'pai-model-viewer', key: 'modules' } as const, [] as PAIModule[],            { shape: 'mods-1'   })
const configAtom  = atom({ plugin: 'pai-model-viewer', key: 'config'  } as const, null as ConfigSummary | null, { shape: 'cfg-1'    })
const statusAtom  = atom({ plugin: 'pai-model-viewer', key: 'status'  } as const, '' as string,                 { shape: 'status-1' })

function effectiveMode(mod: PAIModule, cfg: ConfigSummary): 'perforated' | 'tracked' | null {
  if (cfg.module_ids_to_perforate?.includes(mod.id))          return 'perforated'
  if (cfg.module_ids_to_track?.includes(mod.id))              return 'tracked'
  if (cfg.module_names_to_perforate?.includes(mod.type_name)) return 'perforated'
  if (cfg.module_names_to_track?.includes(mod.type_name))     return 'tracked'
  return null
}

function leafName(mod: PAIModule): string {
  const parts = mod.name.split('.')
  return parts[parts.length - 1] || mod.name
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
async function loadConfig($: any, configPath: string): Promise<{ cfg: ConfigSummary; path: string } | null> {
  if (!configPath) return null
  try {
    const t = await $.fs.read(configPath) as unknown as string
    return { cfg: JSON.parse(t) as ConfigSummary, path: configPath }
  } catch { return null }
}

export const register: Register = (on, options: PluginOptions) => {
  const configPath = (options?.configPath as string | undefined) ?? ''

  on('session.start', async ($, e, next) => {
    await $.command.register({
      name: 'pai-model-viewer',
      description: 'Show perforated model tree — confirm PAI setup is correct',
    })
    try {
      const t = await $.fs.read('pai_model_structure.json') as unknown as string
      await update($, modulesAtom, () => (JSON.parse(t) as { modules: PAIModule[] }).modules ?? [])
    } catch { /* ok */ }
    const result = await loadConfig($, configPath)
    if (result) {
      const { cfg, path } = result
      await update($, configAtom, () => cfg)
      const nP = (cfg.module_ids_to_perforate?.length ?? 0) + (cfg.module_names_to_perforate?.length ?? 0)
      const nT = (cfg.module_ids_to_track?.length ?? 0) + (cfg.module_names_to_track?.length ?? 0)
      await update($, statusAtom, () => `${path}  ·  ${nP} perforate, ${nT} track`)
    } else {
      await update($, statusAtom, () => configPath ? `Could not read ${configPath}` : 'No config path set — run: claude plugin configure pai-model-viewer@perforatedai')
    }
    return next(e)
  })

  on('tool.call', { tool: 'Bash' }, async ($, e, next) => {
    const r = await next(e)
    try {
      const t = await $.fs.read('pai_model_structure.json') as unknown as string
      await update($, modulesAtom, () => (JSON.parse(t) as { modules: PAIModule[] }).modules ?? [])
    } catch { /* ok */ }
    const result = await loadConfig($, configPath)
    if (result) {
      const { cfg, path } = result
      await update($, configAtom, () => cfg)
      const nP = (cfg.module_ids_to_perforate?.length ?? 0) + (cfg.module_names_to_perforate?.length ?? 0)
      const nT = (cfg.module_ids_to_track?.length ?? 0) + (cfg.module_names_to_track?.length ?? 0)
      await update($, statusAtom, () => `${path}  ·  ${nP} perforate, ${nT} track`)
    }
    return r
  })

  on('command.run', { command: 'pai-model-viewer' }, async ($) => {
    await $.ui.open({ id: PANE, title: 'PAI Model' })
    try {
      const t = await $.fs.read('pai_model_structure.json') as unknown as string
      await update($, modulesAtom, () => (JSON.parse(t) as { modules: PAIModule[] }).modules ?? [])
    } catch { /* ok */ }
    const result = await loadConfig($, configPath)
    if (result) {
      const { cfg, path } = result
      await update($, configAtom, () => cfg)
      const nP = (cfg.module_ids_to_perforate?.length ?? 0) + (cfg.module_names_to_perforate?.length ?? 0)
      const nT = (cfg.module_ids_to_track?.length ?? 0) + (cfg.module_names_to_track?.length ?? 0)
      await update($, statusAtom, () => `${path}  ·  ${nP} perforate, ${nT} track`)
    } else {
      await update($, statusAtom, () => configPath ? `Could not read ${configPath}` : 'No config path set — run: claude plugin configure pai-model-viewer@perforatedai')
    }
    return { text: 'PAI model pane opened.' }
  })

  on('ui.render', { component: 'Pane', requestId: PANE }, async ($, e) => {
    const { Box, Text } = $.ui.resolve(e)
    const modules = await read($, modulesAtom)
    const config  = await read($, configAtom)
    const status  = await read($, statusAtom)

    if (config === null) {
      return (
        <Box flexDirection="column" paddingLeft={1} paddingTop={1}>
          <Text color="#D9A441" bold>PAI Model</Text>
          <Text> </Text>
          <Text color="#8A95A0">No configuration yet.</Text>
          <Text> </Text>
          <Text dimColor>Tell Claude: "configure &lt;your script&gt;"</Text>
          <Text dimColor>Claude launches the interactive TUI, you configure,</Text>
          <Text dimColor>press s → Save config and exit.</Text>
          <Text dimColor>This pane shows the annotated model tree.</Text>
        </Box>
      )
    }

    const rootName = (modules[0]?.name ?? '').split('.')[0] ?? 'Model'

    return (
      <Box flexDirection="column" paddingLeft={1} paddingTop={1}>
        <Text color="#D9A441" bold>PAI Model</Text>
        <Text color="#8A95A0">{status}</Text>
        <Text> </Text>

        {modules.length > 0
          ? (
            <Box flexDirection="column">
              <Text>{rootName}</Text>
              {modules.map(mod => {
                const mode   = effectiveMode(mod, config)
                const indent = '  ' + '  '.repeat(mod.depth)
                const label  = `(${leafName(mod)}): ${mod.type_name}`
                const params = mod.direct_param_count > 0
                  ? `  ${(mod.direct_param_count / 1e6).toFixed(2)}M`
                  : ''

                if (mode === 'perforated') return (
                  <Box key={mod.id} flexDirection="row">
                    <Text>{indent}</Text>
                    <Text color="#00A5A5">{label}</Text>
                    <Text color="#00A5A5" dimColor>{params}  ██ perf</Text>
                  </Box>
                )
                if (mode === 'tracked') return (
                  <Box key={mod.id} flexDirection="row">
                    <Text>{indent}</Text>
                    <Text color="#8A95A0">{label}</Text>
                    <Text color="#8A95A0" dimColor>{params}  ── track</Text>
                  </Box>
                )
                return (
                  <Box key={mod.id} flexDirection="row">
                    <Text>{indent}</Text>
                    <Text color="#E5C07B">{label}</Text>
                    {mod.direct_param_count > 0 && <Text color="#E5C07B">{params}</Text>}
                  </Box>
                )
              })}
            </Box>
          )
          : <Text dimColor>No structure file — tell Claude to "configure &lt;script&gt;"</Text>
        }

        <Text> </Text>
        <Text dimColor>██ <Text color="#00A5A5">perforated</Text>  ── <Text color="#8A95A0">tracked</Text>  <Text color="#E5C07B">plain/unset</Text></Text>
        <Text dimColor>Tell Claude to reconfigure &lt;script&gt; to change setup.</Text>
      </Box>
    )
  })
}
