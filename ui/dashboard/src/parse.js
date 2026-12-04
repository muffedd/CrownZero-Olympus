/* Pure parsing of broadcast messages. No imports, so Node can load it in tests.
   Accepts the wrapped envelope ({ vision_to_policy, policy_to_executor_and_ui }) or a bare
   policy_to_executor_and_ui object, as a JSON string or an already parsed object.
   Returns null for anything else. */
export function parsePolicyMessage(raw) {
  let msg = raw
  if (typeof raw === 'string') {
    try { msg = JSON.parse(raw) } catch { return null }
  }
  if (!msg || typeof msg !== 'object') return null
  const policy = msg.policy_to_executor_and_ui ?? (msg.action_card_slot !== undefined ? msg : null)
  if (!policy) return null
  return {
    policy,
    vision: msg.policy_to_executor_and_ui ? msg.vision_to_policy : undefined,
    slot: policy.action_card_slot,
    zone: policy.action_zone_xy,
    plays: Array.isArray(policy.top3_plays) ? policy.top3_plays : [],
  }
}

// One message -> { state?, action? }. Accepts the combined envelope or either unwrapped message.
export function classify(msg) {
  if (!msg || typeof msg !== 'object') return {}
  if (msg.policy_to_executor_and_ui || msg.vision_to_policy) return { state: msg.vision_to_policy, action: msg.policy_to_executor_and_ui }
  if (msg.spatial_grid_b64 && msg.global_vector) return { state: msg }
  if ('action_card_slot' in msg && 'action_zone_xy' in msg) return { action: msg }
  return {}
}
