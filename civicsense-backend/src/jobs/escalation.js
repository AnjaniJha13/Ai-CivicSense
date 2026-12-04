import cron from "node-cron";
import { pool } from "../db/pool.js";
import { logAudit } from "../controllers/adminController.js";
import { getCategorySLAHours, MAX_ESCALATION_LEVEL } from "../utils/geo.js";

const TERMINAL_STATUSES = ["resolved_pending_validation", "closed", "reopened"];

// Persists the same k-step jump that utils/geo.js:deriveEscalation computes on every read:
// k = floor(hoursSinceAction / slaHours), escalation_level <- min(MAX, level + k), and the
// reference timestamp advances by exactly k * slaHours (not "now"), so the period already
// counted here is never counted again by a later sweep or read. See AI CivicSense Sec. 5.4.
async function runEscalationSweep() {
  const { rows } = await pool.query(
    `SELECT token, category, escalation_level, last_action_at, status
     FROM complaints
     WHERE status NOT IN ('resolved_pending_validation', 'closed', 'reopened')`
  );

  for (const c of rows) {
    if (TERMINAL_STATUSES.includes(c.status)) continue;
    const slaHours = getCategorySLAHours(c.category);
    const hoursSinceAction = (Date.now() - new Date(c.last_action_at).getTime()) / 3600000;
    const k = Math.floor(hoursSinceAction / slaHours);
    if (k < 1) continue;

    const nextLevel = Math.min(MAX_ESCALATION_LEVEL, c.escalation_level + k);
    const advanceMs = k * slaHours * 3600000;
    await pool.query(
      `UPDATE complaints
       SET escalation_level = $1, status = 'escalated', last_action_at = last_action_at + make_interval(secs => $2)
       WHERE token = $3`,
      [nextLevel, advanceMs / 1000, c.token]
    );
    await logAudit("system", `Auto-escalated ${c.token} (${c.category}) to Level ${nextLevel} (exceeded ${slaHours}h SLA x${k})`);
    // TODO: trigger Firebase FCM / Twilio SMS notification to the next-level authority here.
  }
}

export function startEscalationJob() {
  // Runs every 15 minutes. Tune via CRON schedule below if your SLA needs differ.
  cron.schedule("*/15 * * * *", () => {
    runEscalationSweep().catch((err) => console.error("Escalation sweep failed:", err));
  });
  console.log("Escalation cron job scheduled (every 15 min, 48h SLA).");
}

// Exported for manual/test runs
export { runEscalationSweep };
