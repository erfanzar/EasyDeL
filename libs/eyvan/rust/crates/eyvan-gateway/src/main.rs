// Copyright (C) 2026 Erfan Zare Chavoshi
// This file is part of Eyvan.
//
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Binary entrypoint for `eyvan-gateway`.

use clap::Parser;

use eyvan_gateway::cli::GatewayArgs;
use eyvan_gateway::eval::run_eval_stdin;
use eyvan_gateway::run_server;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = GatewayArgs::parse();
    if args.eval_router_stdin {
        return run_eval_stdin();
    }
    run_server(args).await
}
