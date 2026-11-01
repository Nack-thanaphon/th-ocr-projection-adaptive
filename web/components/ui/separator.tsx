"use client"; import * as React from "react"; import * as S from "@radix-ui/react-separator"; import { cn } from "@/lib/utils";
export const Separator = ({ className, ...p }: React.ComponentProps<typeof S.Root>) => <S.Root className={cn("h-px w-full shrink-0 bg-border", className)} {...p} />;
