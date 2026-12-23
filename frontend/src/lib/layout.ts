import {
  forceCollide,
  forceLink,
  forceManyBody,
  forceSimulation,
  forceX,
  forceY,
  type SimulationNodeDatum,
} from "d3-force";
import type { Schemas } from "../api/client";

export type Placed = Schemas["GraphNode"] & SimulationNodeDatum & { x: number; y: number; degree: number };

export const radius = (node: Pick<Placed, "kind" | "degree">) =>
  (node.kind === "paper" ? 11 : 6) + Math.min(8, Math.sqrt(node.degree) * 1.4);

/** Computes final positions at once. d3 starts from fixed positions, so the map stays the same. */
export function layOut(graph: Schemas["GraphView"]): { nodes: Placed[]; byId: Map<string, Placed> } {
  const degree = new Map<string, number>();
  for (const { source, target } of graph.edges) {
    degree.set(source, (degree.get(source) ?? 0) + 1);
    degree.set(target, (degree.get(target) ?? 0) + 1);
  }
  const nodes: Placed[] = graph.nodes.map((node) => ({
    ...node,
    x: undefined as unknown as number,
    y: undefined as unknown as number,
    degree: degree.get(node.id) ?? 0,
  }));
  forceSimulation(nodes)
    .force(
      "link",
      forceLink<Placed, { source: string | Placed; target: string | Placed }>(
        graph.edges.map(({ source, target }) => ({ source, target })),
      )
        .id((node) => node.id)
        .distance(70),
    )
    .force("charge", forceManyBody().strength(-190))
    .force("x", forceX(0).strength(0.05))
    .force("y", forceY(0).strength(0.07))
    .force("collide", forceCollide<Placed>((node) => radius(node) + 10))
    .stop()
    .tick(300);
  return { nodes, byId: new Map(nodes.map((node) => [node.id, node])) };
}
