"use client"; import * as React from "react"; import * as S from "@radix-ui/react-select"; import { Check, ChevronDown } from "lucide-react"; import { cn } from "@/lib/utils";
export const Select = S.Root; export const SelectValue = S.Value;
export const SelectTrigger = ({ className, children, ...p }: React.ComponentProps<typeof S.Trigger>) => (
  <S.Trigger className={cn("flex h-9 w-full items-center justify-between gap-2 rounded-md border bg-white px-3 text-sm shadow-xs focus:outline-none focus:ring-2 focus:ring-ring [&>span]:truncate", className)} {...p}>
    {children}<S.Icon asChild><ChevronDown className="h-4 w-4 shrink-0 opacity-50" /></S.Icon></S.Trigger>);
export const SelectContent = ({ className, children, ...p }: React.ComponentProps<typeof S.Content>) => (
  <S.Portal><S.Content position="popper" sideOffset={4} className={cn("z-50 max-h-80 min-w-[var(--radix-select-trigger-width)] overflow-hidden rounded-md border bg-white shadow-md", className)} {...p}>
    <S.Viewport className="p-1">{children}</S.Viewport></S.Content></S.Portal>);
export const SelectItem = ({ className, children, ...p }: React.ComponentProps<typeof S.Item>) => (
  <S.Item className={cn("relative flex w-full cursor-default select-none items-center rounded-sm py-1.5 pl-2 pr-8 text-sm outline-none data-[highlighted]:bg-accent", className)} {...p}>
    <span className="absolute right-2 flex h-3.5 w-3.5 items-center justify-center"><S.ItemIndicator><Check className="h-4 w-4" /></S.ItemIndicator></span>
    <S.ItemText>{children}</S.ItemText></S.Item>);
