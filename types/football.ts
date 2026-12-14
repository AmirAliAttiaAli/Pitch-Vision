export interface MatchSummaryStats {
  frames_processed?: number;
  ball_detected_frames?: number;
  possession_frames?: number;
  passes_detected?: number;
  completed_passes?: number;
  interceptions?: number;
  incomplete_passes?: number;
  progressive_passes?: number;
  offside_checks?: number;
  offside_decisions?: {
    offside: number;
    onside: number;
    ambiguous_uncertain: number;
  };
  temporal_scorer?: string;
}

export interface EvalPRF {
  tp: number;
  fp: number;
  fn: number;
  precision: number;
  recall: number;
  f1: number;
  mean_time_error_sec?: number | null;
}

export interface MatchEvaluation {
  note?: string;
  pass_evaluation?: {
    time_tolerance_sec: number;
    overall: EvalPRF;
    by_pass_length?: Record<string, EvalPRF>;
    by_outcome?: Record<string, EvalPRF>;
    progressive?: EvalPRF;
  } | null;
  offside_evaluation?: {
    decisive_metrics: EvalPRF;
    total_ground_truth: number;
    total_predicted: number;
    ambiguous_predicted: number;
    ambiguous_rate: number;
    confusion: Record<string, Record<string, number>>;
  } | null;
}

export interface MatchRecord {
  id: string;
  title: string;
  source_type: string;
  coordinate_mode: string;
  fps: number;
  frames_processed: number;
  scene_cuts: number[];
  team_a_name: string;
  team_b_name: string;
  summary: MatchSummaryStats;
  evaluation?: MatchEvaluation | null;
  created_at: string;
}

export interface PassEventRow {
  id?: string;
  match_id: string;
  event_id: string;
  start_frame: number;
  end_frame: number;
  start_time: number;
  end_time: number;
  actor_track_id: number;
  receiver_track_id: number | null;
  team_id: number;
  receiver_team_id: number | null;
  outcome: string;
  pass_length_class: string;
  is_progressive: boolean;
  distance_m: number | null;
  distance_px: number;
  ball_speed_mps: number | null;
  ball_speed_px_per_sec: number;
  start_pos: [number, number];
  end_pos: [number, number];
  coordinate_mode: string;
  confidence: number;
  temporal_model_score: number | null;
  uncertainty_flags: string[];
  participants: number[];
}

export interface SnapshotPlayer {
  track_id: number;
  team_id: number;
  role: string;
  x: number;
  y: number;
}

export interface OffsideEventRow {
  id?: string;
  match_id: string;
  event_id: string;
  frame_id: number;
  timestamp: number;
  pass_event_id: string | null;
  actor_track_id: number;
  target_track_id: number;
  team_id: number;
  second_last_defender_id: number | null;
  attacking_direction: number;
  offside_line_x: number;
  attacker_x: number;
  ball_x: number;
  margin_m: number | null;
  margin_px: number;
  uncertainty_m: number | null;
  uncertainty_px: number;
  decision: string;
  confidence: number;
  coordinate_mode: string;
  uncertainty_flags: string[];
  snapshot?: {
    players: SnapshotPlayer[];
    ball: { x: number; y: number } | null;
  } | null;
}

export interface PlayerNodeMetric {
  track_id: number;
  team_id: number;
  avg_x: number;
  avg_y: number;
  passes_sent: number;
  passes_received: number;
  total_involvement: number;
  out_degree: number;
  in_degree: number;
  betweenness_centrality: number;
  pagerank_centrality: number;
}

export interface PassEdgeMetric {
  source_id: number;
  target_id: number;
  weight: number;
  progressive_count: number;
  avg_distance: number;
  avg_confidence: number;
}

export interface PassingNetworkRow {
  id?: string;
  match_id: string;
  team_id: number;
  team_name: string;
  coordinate_mode: string;
  summary: {
    total_completed_passes: number;
    unique_players: number;
    unique_connections: number;
    network_density: number;
    reciprocity: number;
    avg_pass_distance: number;
    distance_unit: string;
    progressive_pass_rate: number;
    involvement_gini: number;
    top_hub_track_id: number | null;
  };
  nodes: Record<string, PlayerNodeMetric>;
  edges: PassEdgeMetric[];
}

export interface MatchDetailResponse {
  match: MatchRecord;
  pass_events: PassEventRow[];
  offside_events: OffsideEventRow[];
  passing_networks: PassingNetworkRow[];
}
