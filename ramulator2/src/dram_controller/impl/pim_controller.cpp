#include "dram_controller/controller.h"
#include "memory_system/memory_system.h"

namespace Ramulator {

class PIMController final : public IDRAMController, public Implementation {
  RAMULATOR_REGISTER_IMPLEMENTATION(IDRAMController, PIMController, "PIM", "A generic PIM controller (DDR BitAcc).");
  private:
    std::deque<Request> pending;          // A queue for read requests that are about to finish (callback after RL)

    ReqBuffer m_active_buffer;            // Buffer for requests being served. This has the highest priority 
    ReqBuffer m_priority_buffer;          // Buffer for high-priority requests (e.g., maintenance like refresh).
    ReqBuffer m_read_buffer;              // Read request buffer
    ReqBuffer m_write_buffer;             // Write request buffer
    ReqBuffer m_pim_buffer;               // PIM request buffer (in-order, higher priority than read/write buffer, lower priority than priority buffer)

    int m_row_addr_idx = -1;

    float m_wr_low_watermark;
    float m_wr_high_watermark;
    bool  m_is_write_mode = false;

    std::vector<IControllerPlugin*> m_plugins;

    size_t s_num_row_hits = 0;
    size_t s_num_row_misses = 0;
    size_t s_num_row_conflicts = 0;

    bool is_pim = false;
    // Merged semantic commands occupy one or both of the two execution
    // resources of a BitAcc rank: the bank-level PEs and their arrays, and the
    // DIMM-level PE together with the DIMM-bank data bus. A request declares the
    // resources it occupies and the resources that must be idle before it can
    // issue (Request::resource_uses / resource_waits). By default, a request
    // occupies and waits for both, which keeps the rank strictly serial.
    Clk_t m_bank_busy_until = 0;
    Clk_t m_dimm_busy_until = 0;

    bool resources_busy(const Request& req) const {
      return ((req.resource_waits & Request::kBankResource) && m_clk < m_bank_busy_until) ||
             ((req.resource_waits & Request::kDimmResource) && m_clk < m_dimm_busy_until);
    }

  public:
    void init() override {
      m_wr_low_watermark =  param<float>("wr_low_watermark").desc("Threshold for switching back to read mode.").default_val(0.2f);
      m_wr_high_watermark = param<float>("wr_high_watermark").desc("Threshold for switching to write mode.").default_val(0.8f);

      m_scheduler = create_child_ifce<IScheduler>();
      m_refresh = create_child_ifce<IRefreshManager>();    

      if (m_config["plugins"]) {
        YAML::Node plugin_configs = m_config["plugins"];
        for (YAML::iterator it = plugin_configs.begin(); it != plugin_configs.end(); ++it) {
          m_plugins.push_back(create_child_ifce<IControllerPlugin>(*it));
        }
      }
    };

    void setup(IFrontEnd* frontend, IMemorySystem* memory_system) override {
      m_dram = memory_system->get_ifce<IDRAM>();
      m_row_addr_idx = m_dram->m_levels("row");
      m_priority_buffer.max_size = 512*3 + 32;
    };

    bool send(Request& req) override {
      req.final_command = m_dram->m_request_translations(req.type_id);

      // Forward existing write requests to incoming read requests
      if (req.type_id == Request::Type::Read) {
        auto compare_addr = [req](const Request& wreq) {
          return wreq.addr == req.addr;
        };
        if (std::find_if(m_write_buffer.begin(), m_write_buffer.end(), compare_addr) != m_write_buffer.end()) {
          // The request will depart at the next cycle
          req.depart = m_clk + 1;
          pending.push_back(req);
          return true;
        }
      }

      // Else, enqueue them to corresponding buffer based on request type id
      bool is_success = false;
      req.arrive = m_clk;
      switch (req.type_id) {
        case Request::Type::Read:           is_success = m_read_buffer.enqueue(req);  break;
        case Request::Type::Write:          is_success = m_write_buffer.enqueue(req); break;
        case Request::Type::PIM_MAC_AB:     is_success = m_pim_buffer.enqueue(req);   break;
        case Request::Type::PIM_MAC_SB:     is_success = m_pim_buffer.enqueue(req);   break;
        case Request::Type::PIM_MAC_PB:     is_success = m_pim_buffer.enqueue(req);   break;
        case Request::Type::PIM_WR_GB:      is_success = m_pim_buffer.enqueue(req);   break;
        case Request::Type::PIM_MV_SB:      is_success = m_pim_buffer.enqueue(req);   break;
        case Request::Type::PIM_MV_GB:      is_success = m_pim_buffer.enqueue(req);   break;
        case Request::Type::PIM_SFM:        is_success = m_pim_buffer.enqueue(req);   break;
        case Request::Type::PIM_SET_MODEL:  is_success = m_pim_buffer.enqueue(req);   break;
        case Request::Type::PIM_SET_HEAD:   is_success = m_pim_buffer.enqueue(req);   break;
        case Request::Type::PIM_BARRIER:    is_success = m_pim_buffer.enqueue(req);   break;
        case Request::Type::BITACC_LUT_GEN:
          throw std::runtime_error("BITACC_LUT_GEN is deprecated: LUT generation is host-side and must not be enqueued in DRAM controller.");
        case Request::Type::BITACC_LUT_BCAST: is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_BLU:
          throw std::runtime_error("BITACC_BLU is deprecated: BLU matmul must be represented by LD requests plus compute latency.");
        case Request::Type::BITACC_ACC:       is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_KV_WB:     is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_ATTN_RD:   is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_ATTN_WR:   is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_FC_RD:     is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_PRE_ATTN_NORM:         is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_PRE_ATTN_NORM_TAIL:    is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_ST_WAIT_QKV:           is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_ST_WAIT_QKV_TAIL:      is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_ALL_BANK_QKT:          is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_ALL_BANK_POST:         is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_ALL_BANK_WRITE_P_BACK: is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_ALL_BANK_PV:           is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_ALL_BANK_WRITE_H_EQ_PV:is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_WAIT_WO:               is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_WAIT_WO_TAIL:          is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_PRE_MLP_NORM:          is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_PRE_MLP_NORM_TAIL:     is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_WAIT_UP:               is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_WAIT_UP_TAIL:          is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_WAIT_GATE:             is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_WAIT_GATE_TAIL:        is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_MLP_FUSION:            is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_MLP_FUSION_TAIL:       is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_WAIT_DOWN:             is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_WAIT_DOWN_TAIL:        is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_MLP_RESIDUAL_SUM:      is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_MLP_RESIDUAL_SUM_TAIL: is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_ALL_BANK_LUT_GEN_AND_LOAD: is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_ALL_BANK_LUT_WEIGHT_FETCH_AND_COMPUTE:  is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_ALL_BANK_DEQUANT:          is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_ALL_BANK_WRITE_K_CURRENT:  is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_ALL_BANK_WRITE_V_CURRENT:  is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_DIMM_BUFFER_CONCAT_WRITE:  is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_ALL_BANK_ROPE:             is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_ALL_BANK_READ_K_CACHE:     is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_ALL_BANK_READ_V_CACHE:     is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_EMBEDDING:                 is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_HOST_XFER:                 is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_CPU_NORM:                  is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_LM_HEAD:                   is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_TOPK:                      is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_RMS_ATTN:                  is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_RMS_MLP:                   is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_QUANT:                     is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_MLP_FUSION_V2:             is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_FINAL_RES:                 is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_BLOCK_END:                 is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_ALL_BANK_LUT_LOAD:         is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_ALL_BANK_BITLINEAR:        is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_ALL_BANK_DEQUANT_ROPE:     is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_ALL_BANK_WR_K_CURRENT:     is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_ALL_BANK_WR_V_CURRENT:     is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_ALL_BANK_RD_K_CACHE:       is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_ALL_BANK_QKT_V2:           is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_ALL_BANK_POST_V2:          is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_ALL_BANK_RD_V_CACHE:       is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_ALL_BANK_PV_V2:            is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_ATTN_XFER:                 is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_LINEAR_XFER:               is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_ALL_BANK_RD_K_V_CACHE:     is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_QKT_XFER:                  is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_PV_XFER:                   is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_POST_SCORE_BCAST:          is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_TOKEN_DONE:                is_success = m_pim_buffer.enqueue(req); break;
        case Request::Type::BITACC_QKT_REDUCE:                is_success = m_pim_buffer.enqueue(req); break;
        default: throw std::runtime_error("Invalid request type!");
      }

      if (!is_success) {
        // We could not enqueue the request
        req.arrive = -1;
        return false;
      }

      return true;
    };

    bool priority_send(Request& req) override {
      req.final_command = m_dram->m_request_translations(req.type_id);

      bool is_success = false;
      is_success = m_priority_buffer.enqueue(req);
      return is_success;
    }

    void tick() override {
      m_clk++;

      // 1. Serve completed reads
      serve_completed_reads();

      m_refresh->tick();

      ReqBuffer::iterator req_it;

      // 2. Try to find a request to serve. A request whose resources are still
      // occupied by a merged semantic command cannot issue; the queues are FIFO,
      // so no later request bypasses it. Refresh requests wait for both
      // resources.
      ReqBuffer* buffer = nullptr;
      bool request_found = schedule_request(req_it, buffer) && !resources_busy(*req_it);

      // 3. Finally, issue the command selected for this tick. BLOCK_END is a
      // zero-latency trace marker, so it does not consume the single work-command
      // issue slot and may share a controller cycle with the next command.
      auto issue_selected = [&]() {
        m_dram->issue_command(req_it->command, req_it->addr_vec);

        // Update plugins while req_it is still valid so trace plugins can
        // record the exact decoded addr_vec of the issued command.
        for (auto plugin : m_plugins) {
          plugin->update(request_found, req_it);
        }

        // If we are issuing the last command, set depart clock cycle and move the request to the pending queue
        if (req_it->command == req_it->final_command) {
          if (req_it->occupancy_cycles > 0) {
            const Clk_t busy_until = m_clk + req_it->occupancy_cycles;
            if (req_it->resource_uses & Request::kBankResource) {
              m_bank_busy_until = std::max(m_bank_busy_until, busy_until);
            }
            if (req_it->resource_uses & Request::kDimmResource) {
              m_dimm_busy_until = std::max(m_dimm_busy_until, busy_until);
            }
          }
          if (req_it->type_id == Request::Type::Read) {
            req_it->depart = m_clk + m_dram->m_read_latency;
            pending.push_back(*req_it);
          } else if (req_it->type_id == Request::Type::Write) {
            // TODO: Add code to update statistics
          }
          buffer->remove(req_it);
        } else {
          if (!is_pim) {
            if (m_dram->m_command_meta(req_it->command).is_opening) {
              m_active_buffer.enqueue(*req_it);
              buffer->remove(req_it);
            }
          }
        }
      };

      bool issued_any = false;
      while (request_found &&
             req_it->command == m_dram->m_commands("BLOCK_END")) {
        issue_selected();
        issued_any = true;
        request_found = schedule_request(req_it, buffer) && !resources_busy(*req_it);
      }

      // DDR5-BITACC remains single-issue for all commands that perform work.
      if (request_found) {
        issue_selected();
        issued_any = true;
      } else if (!issued_any) {
        // No command issued this tick; let plugins observe the idle cycle.
        for (auto plugin : m_plugins) {
          plugin->update(request_found, req_it);
        }
      }
    };


    bool is_pending() override {
      bool is_pending = m_active_buffer.size() || m_priority_buffer.size() ||
                        m_read_buffer.size() || m_write_buffer.size() ||
                        m_pim_buffer.size() || pending.size() ||
                        (m_clk < std::max(m_bank_busy_until, m_dimm_busy_until));
      return is_pending;
    };

  private:
    /**
     * @brief    Helper function to serve the completed read requests
     * @details
     * This function is called at the beginning of the tick() function.
     * It checks the pending queue to see if the top request has received data from DRAM.
     * If so, it finishes this request by calling its callback and poping it from the pending queue.
     */
    void serve_completed_reads() {
      if (pending.size()) {
        // Check the first pending request
        auto& req = pending[0];
        if (req.depart <= m_clk) {
          // Request received data from dram
          if (req.depart - req.arrive > 1) {
            // Check if this requests accesses the DRAM or is being forwarded.
            // TODO add the stats back
          }

          if (req.callback) {
            // If the request comes from outside (e.g., processor), call its callback
            req.callback(req);
          }
          // Finally, remove this request from the pending queue
          pending.pop_front();
        }
      };
    };


    /**
     * @brief    Checks if we need to switch to write mode
     * 
     */
    void set_write_mode() {
      if (!m_is_write_mode) {
        if ((m_write_buffer.size() > m_wr_high_watermark * m_write_buffer.max_size) || m_read_buffer.size() == 0) {
          m_is_write_mode = true;
        }
      } else {
        if ((m_write_buffer.size() < m_wr_low_watermark * m_write_buffer.max_size) && m_read_buffer.size() != 0) {
          m_is_write_mode = false;
        }
      }
    };


    /**
     * @brief    Helper function to find a request to schedule from the buffers.
     * 
     */
    bool schedule_request(ReqBuffer::iterator& req_it, ReqBuffer*& req_buffer) {
      bool request_found = false;
      // 2.1    First, check the act buffer to serve requests that are already activating (avoid useless ACTs)
      if (req_it= m_scheduler->get_best_request(m_active_buffer); req_it != m_active_buffer.end()) {
        if (m_dram->check_ready(req_it->command, req_it->addr_vec)) {
          request_found = true;
          req_buffer = &m_active_buffer;
        }
      }

      // 2.2    If no requests can be scheduled from the act buffer, check the rest of the buffers
      if (!request_found) {
        // 2.2.1    We first check the priority buffer to prioritize e.g., maintenance requests
        if (m_priority_buffer.size() != 0) {
          req_buffer = &m_priority_buffer;
          req_it = m_priority_buffer.begin();
          req_it->command = m_dram->get_preq_command(req_it->final_command, req_it->addr_vec);
          
          request_found = m_dram->check_ready(req_it->command, req_it->addr_vec);
          if (!request_found & m_priority_buffer.size() != 0) {
            return false;
          }
        }

        is_pim = false;
        // 2.2.2    If no request to be scheduled in the priority buffer, check the pim buffer for PIM operations.
        if (!request_found) {
          auto& buffer = m_pim_buffer;
          // Semantic BitAcc traces encode conservative dependencies in program
          // order. Keep the PIM queue strictly FIFO so row hits cannot bypass
          // preceding row reads or their following compute barriers.
          if (req_it = buffer.begin(); req_it != buffer.end()) {
            req_it->command = m_dram->get_preq_command(req_it->final_command, req_it->addr_vec);
            request_found = m_dram->check_ready(req_it->command, req_it->addr_vec);
            req_buffer = &buffer;
          }
          if (request_found) {
            is_pim = true;
          }
        }


        // 2.2.3    If no request to be scheduled in the priority buffer, check the read and write buffers.
        if (!request_found) {
          // Query the write policy to decide which buffer to serve
          set_write_mode();
          auto& buffer = m_is_write_mode ? m_write_buffer : m_read_buffer;
          if (req_it = m_scheduler->get_best_request(buffer); req_it != buffer.end()) {
            request_found = m_dram->check_ready(req_it->command, req_it->addr_vec);
            req_buffer = &buffer;
          }
        }
      }

      // 2.3 If we find a request to schedule, we need to check if it will close an opened row in the active buffer.
      if (request_found) {
        if (m_dram->m_command_meta(req_it->command).is_closing) {
          std::vector<Addr_t> rowgroup((req_it->addr_vec).begin(), (req_it->addr_vec).begin() + m_row_addr_idx);

          // Search the active buffer with the row address (inkl. banks, etc.)
          for (auto _it = m_active_buffer.begin(); _it != m_active_buffer.end(); _it++) {
            std::vector<Addr_t> _it_rowgroup(_it->addr_vec.begin(), _it->addr_vec.begin() + m_row_addr_idx);
            if (rowgroup == _it_rowgroup) {
              // Invalidate this scheduling outcome if we are to interrupt a request in the active buffer
              request_found = false;
            }
          }
        }
      }

      return request_found;
    }

};
  
}   // namespace Ramulator
