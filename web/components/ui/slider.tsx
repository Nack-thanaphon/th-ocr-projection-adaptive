"use client"; import * as React from "react"; import * as S from "@radix-ui/react-slider"; import { cn } from "@/lib/utils";
export const Slider = ({ className, ...p }: React.ComponentProps<typeof S.Root>) => (
  <S.Root className={cn("relative flex w-full touch-none select-none items-center py-1", className)} {...p}>
    <S.Track className="relative h-1.5 w-full grow overflow-hidden rounded-full bg-muted"><S.Range className="absolute h-full bg-primary" /></S.Track>
    <S.Thumb className="block h-4 w-4 rounded-full border border-primary/50 bg-white shadow focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring cursor-grab" />
  </S.Root>);
