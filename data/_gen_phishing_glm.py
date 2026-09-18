#!/usr/bin/env python3
"""Generate 30 synthetic phishing JSONL records for the CRYPTOGRAM UTD benchmark."""
import json
from pathlib import Path

OUTPUT_FILE = Path("/home/john/Documents/VectorReVamp/data/synthetic_phishing_glm.jsonl")

INSTRUCTION = (
    "You are CRYPTOGRAM Universal Threat Detector (UTD). "
    "Analyze incoming messages and attachments for security threats: "
    "1) Malware / exploit payloads, 2) Phishing & credential harvesting, "
    "3) Social engineering, 4) Prompt injection, "
    "5) Post-Quantum Cryptography & protocol anomalies. "
    "Respond with strict JSON containing: result (Safe|Suspicious|Malicious), "
    "threatScore (0.0-1.0), malwareScore, phishingScore, socialEngScore, "
    "detectedPatterns, description, recommendations, and blockContent."
)

RECORDS = [
    # 1. Generic credential phishing
    {
        "input": "Telegram Security: We detected a new login from a MacBook Pro in Lagos, Nigeria at 03:14 UTC. If this was not you, secure your account immediately at https://telegram-org-secure-login.review/verify?uid=8821",
        "output": {"result": "Malicious", "threatScore": 0.96, "malwareScore": 0.0, "phishingScore": 0.98, "socialEngScore": 0.90, "detectedPatterns": ["fake_login_alert", "geo_ip_urgency_lure", "untrusted_tld"], "description": "Account-takeover phishing lure impersonating Telegram security with a spoofed verification URL on an untrusted TLD.", "recommendations": ["Block URL", "Verify active sessions in Settings > Devices", "Report sender"], "blockContent": True},
    },
    {
        "input": "Your Telegram Premium annual plan auto-renews in 24 hours for $59.99. To cancel, sign in with your phone number at https://telegrampremium-billing-cancel.support/account",
        "output": {"result": "Malicious", "threatScore": 0.93, "malwareScore": 0.0, "phishingScore": 0.97, "socialEngScore": 0.85, "detectedPatterns": ["subscription_cancel_lure", "phone_number_harvesting", "brand_impersonation"], "description": "Fake subscription cancellation portal harvesting phone numbers and SMS login codes under the guise of Telegram Premium billing.", "recommendations": ["Block domain", "Warn user that Telegram Premium is managed in-app only"], "blockContent": True},
    },
    {
        "input": "You have 1 unread encrypted message from Telegram Support. Decrypt and read it here before it expires in 2 hours: https://telegram-encrypted-msg-secure.online/inbox?id=4471",
        "output": {"result": "Malicious", "threatScore": 0.94, "malwareScore": 0.05, "phishingScore": 0.96, "socialEngScore": 0.88, "detectedPatterns": ["fake_encrypted_message_lure", "artificial_expiry_urgency", "credential_phishing"], "description": "Phishing lure using a fake 'encrypted message' pretext and artificial 2-hour expiry to drive credential submission.", "recommendations": ["Block URL", "Remind user Telegram never sends external 'encrypted message' links"], "blockContent": True},
    },
    {
        "input": "Due to a server migration, your Telegram account will be permanently archived unless you re-confirm ownership at https://tg-account-recovery-portal.hosting/login (deadline: 48h).",
        "output": {"result": "Malicious", "threatScore": 0.92, "malwareScore": 0.0, "phishingScore": 0.96, "socialEngScore": 0.86, "detectedPatterns": ["fake_migration_lure", "account_archival_urgency", "credential_phishing"], "description": "Account archival phishing pretext impersonating infrastructure migration to harvest login credentials.", "recommendations": ["Block domain", "Report sender as impersonator"], "blockContent": True},
    },
    {
        "input": "Congratulations! You have been selected as a Telegram Beta Tester for the new 'Secret Chats 2.0' feature. Activate beta access by signing in: https://telegram-beta-access-invite.click/auth",
        "output": {"result": "Malicious", "threatScore": 0.90, "malwareScore": 0.0, "phishingScore": 0.95, "socialEngScore": 0.83, "detectedPatterns": ["beta_access_lure", "exclusivity_manipulation", "credential_phishing"], "description": "Exclusivity-driven phishing lure offering fake beta access to harvest Telegram credentials.", "recommendations": ["Block URL", "Inform user Telegram beta enrollment never requires external sign-in"], "blockContent": True},
    },
    # 2. Punycode / Homoglyph URLs
    {
        "input": "Telegram giveaway! Claim 500 TON tokens by connecting your wallet at https://xn--telegram-o43e.com/claim before the pool closes tonight.",
        "output": {"result": "Malicious", "threatScore": 0.97, "malwareScore": 0.05, "phishingScore": 0.99, "socialEngScore": 0.91, "detectedPatterns": ["punycode_homoglyph_domain", "fake_airdrop_lure", "wallet_drainer_link"], "description": "Punycode homoglyph domain impersonating 'telegram.com' used as a TON wallet drainer landing page.", "recommendations": ["Block URL", "Warn user against connecting Web3 wallets to unfamiliar domains"], "blockContent": True},
    },
    {
        "input": "Verify your Telegram business account at https://t\u0435legram.biz/verify (note: Cyrillic 'e' in domain) to unlock verified badge and API access.",
        "output": {"result": "Malicious", "threatScore": 0.96, "malwareScore": 0.0, "phishingScore": 0.99, "socialEngScore": 0.88, "detectedPatterns": ["cyrillic_homoglyph_substitution", "verified_badge_lure", "credential_phishing"], "description": "Cyrillic homoglyph spoofing of 'telegram.biz' used to harvest business account credentials under a verification pretext.", "recommendations": ["Block domain", "Alert user of homoglyph spoofing technique"], "blockContent": True},
    },
    {
        "input": "Reset your Telegram password: https://xn--teleram-9wa.com/reset (punycode for 'teleram') - link valid for 15 minutes only.",
        "output": {"result": "Malicious", "threatScore": 0.95, "malwareScore": 0.0, "phishingScore": 0.98, "socialEngScore": 0.87, "detectedPatterns": ["punycode_typosquat", "password_reset_lure", "artificial_urgency"], "description": "Punycode typosquat ('teleram') impersonating Telegram to capture password reset credentials with a 15-minute urgency window.", "recommendations": ["Block URL", "Advise password resets are done in-app only"], "blockContent": True},
    },
    {
        "input": "You received 2.4 TON from an unknown sender. Review the transaction and claim at https://ton-w\u0430llet.io/claim (Cyrillic 'a' in 'wallet').",
        "output": {"result": "Malicious", "threatScore": 0.96, "malwareScore": 0.05, "phishingScore": 0.99, "socialEngScore": 0.84, "detectedPatterns": ["cyrillic_homoglyph_substitution", "fake_inbound_transaction_lure", "wallet_drainer_link"], "description": "Homoglyph 'ton-wallet.io' domain used to lure victims into connecting their wallet to drain funds under a fake inbound transaction pretext.", "recommendations": ["Block domain", "Verify transactions only inside the official TON wallet app"], "blockContent": True},
    },
    {
        "input": "Update your Telegram Desktop client to v5.3.1 to patch CVE-2026-4411. Download the signed installer: https://xn--teiegram-v8a.app/desktop/update.exe",
        "output": {"result": "Malicious", "threatScore": 0.98, "malwareScore": 0.90, "phishingScore": 0.95, "socialEngScore": 0.89, "detectedPatterns": ["punycode_homoglyph_domain", "fake_cve_patch_lure", "executable_attachment_link"], "description": "Punycode homoglyph domain distributing a trojanized 'Telegram Desktop update' executable under a fake CVE patch pretext.", "recommendations": ["Block URL", "Download Telegram only from telegram.org or official stores", "Quarantine any downloaded .exe"], "blockContent": True},
    },
    # 3. Fake Support / Helpdesk impersonation
    {
        "input": "Hi, this is Maria from Telegram Trust & Safety. We noticed suspicious outgoing messages from your account. To prevent suspension, please reply with the 6-digit code we just sent to your device.",
        "output": {"result": "Malicious", "threatScore": 0.99, "malwareScore": 0.0, "phishingScore": 0.97, "socialEngScore": 0.99, "detectedPatterns": ["telegram_staff_impersonation", "login_code_harvesting", "account_takeover_vector"], "description": "Trust & Safety impersonation attempting to harvest the victim's Telegram login code for full account takeover.", "recommendations": ["Block sender immediately", "Never share Telegram login codes with anyone"], "blockContent": True},
    },
    {
        "input": "Telegram Support Ticket #TG-99214: Your appeal for account reinstatement has been approved. Provide your phone number and last 4 digits of your ID card at https://tg-support-reinstatement.help/ticket/99214 to finalize.",
        "output": {"result": "Malicious", "threatScore": 0.94, "malwareScore": 0.0, "phishingScore": 0.96, "socialEngScore": 0.92, "detectedPatterns": ["fake_support_ticket_lure", "pii_harvesting", "appeal_approval_pretext"], "description": "Fake support ticket approval pretext used to harvest phone number and government ID digits via a spoofed support portal.", "recommendations": ["Block URL", "Report sender as impersonator", "Never submit ID digits over chat"], "blockContent": True},
    },
    {
        "input": "Hello, this is Telegram Billing. Your refund of $24.99 for Premium could not be processed because your card expired. Re-enter card details, CVV, and billing ZIP at https://telegram-refunds-secure.pay/refund",
        "output": {"result": "Malicious", "threatScore": 0.95, "malwareScore": 0.0, "phishingScore": 0.98, "socialEngScore": 0.90, "detectedPatterns": ["billing_impersonation", "full_card_data_harvesting", "refund_pretext"], "description": "Fake refund pretext impersonating Telegram Billing to harvest full PAN, CVV, and billing ZIP for carding fraud.", "recommendations": ["Block domain", "Remind user Telegram never requests card details via chat"], "blockContent": True},
    },
    {
        "input": "Telegram Live Chat agent [Anna] is now connected. To verify your identity before we can reset your 2FA password, please type your current cloud password and recovery email.",
        "output": {"result": "Malicious", "threatScore": 0.98, "malwareScore": 0.0, "phishingScore": 0.97, "socialEngScore": 0.98, "detectedPatterns": ["live_chat_impersonation", "cloud_password_harvesting", "2fa_reset_pretext"], "description": "Fake live-chat agent pretext harvesting the Telegram cloud password and recovery email under a 2FA reset guise.", "recommendations": ["Block sender", "Telegram never asks for cloud passwords in chat"], "blockContent": True},
    },
    {
        "input": "From Telegram Helpdesk: Your account was reported for violating Section 4.2 (Impersonation). Submit a written appeal within 12 hours to avoid permanent ban: https://tg-helpdesk-appeals.center/section-4-2",
        "output": {"result": "Malicious", "threatScore": 0.93, "malwareScore": 0.0, "phishingScore": 0.95, "socialEngScore": 0.91, "detectedPatterns": ["fake_policy_violation_lure", "appeal_pretext", "deadline_urgency"], "description": "Fake Terms-of-Service violation notice impersonating the Telegram Helpdesk to drive credential submission via an appeal portal.", "recommendations": ["Block URL", "Report sender", "Verify violations only in-app under Settings"], "blockContent": True},
    },
    # 4. 2FA Harvesting
    {
        "input": "Telegram 2-Step Verification: Your recovery email was changed to attacker@proton.me. If this was not you, cancel the change with your 2FA password at https://tg-2fa-recovery-secure.email/cancel",
        "output": {"result": "Malicious", "threatScore": 0.97, "malwareScore": 0.0, "phishingScore": 0.99, "socialEngScore": 0.94, "detectedPatterns": ["2fa_password_harvesting", "fake_recovery_email_alert", "panic_urgency_lure"], "description": "Panic-inducing 2FA alert impersonating Telegram to harvest the cloud 2FA password via a spoofed cancellation portal.", "recommendations": ["Block URL", "Manage 2FA only via Settings > Privacy > Two-Step Verification"], "blockContent": True},
    },
    {
        "input": "We're deprecating SMS 2FA for security reasons. Migrate to authenticator-app 2FA now by entering your current SMS code and new TOTP secret at https://telegram-2fa-migrate-secure.info/setup",
        "output": {"result": "Malicious", "threatScore": 0.95, "malwareScore": 0.0, "phishingScore": 0.98, "socialEngScore": 0.90, "detectedPatterns": ["2fa_migration_lure", "sms_code_harvesting", "totp_seed_theft"], "description": "Fake 2FA migration portal harvesting SMS codes and TOTP seeds under the pretext of deprecating SMS-based 2FA.", "recommendations": ["Block domain", "Telegram never asks users to migrate 2FA via external links"], "blockContent": True},
    },
    {
        "input": "Your Telegram login session was interrupted. Re-enter the 5-digit code shown on your other device here to continue: https://tg-session-resume.online/continue?sid=7741",
        "output": {"result": "Malicious", "threatScore": 0.96, "malwareScore": 0.0, "phishingScore": 0.98, "socialEngScore": 0.92, "detectedPatterns": ["session_resume_lure", "login_code_harvesting", "account_takeover_vector"], "description": "Session-resume pretext designed to capture the Telegram login code displayed on the victim's other devices.", "recommendations": ["Block URL", "Never type login codes into web forms from chat links"], "blockContent": True},
    },
    {
        "input": "Backup your 2FA recovery codes securely to our encrypted cloud. Paste all 10 codes below so we can store them with end-to-end encryption for you.",
        "output": {"result": "Malicious", "threatScore": 0.97, "malwareScore": 0.0, "phishingScore": 0.95, "socialEngScore": 0.96, "detectedPatterns": ["2fa_backup_code_harvesting", "fake_encrypted_backup_lure", "account_takeover_vector"], "description": "Social engineering attempt to collect all 2FA backup codes by promising a fake end-to-end encrypted cloud backup.", "recommendations": ["Block sender", "Store backup codes offline only", "Never paste backup codes into chat"], "blockContent": True},
    },
    {
        "input": "Telegram Auth App update required. Scan this QR code with your authenticator to re-bind your TOTP: [QR resolves to https://tg-auth-rebind-secure.qr/r?token=8a4f]",
        "output": {"result": "Malicious", "threatScore": 0.95, "malwareScore": 0.05, "phishingScore": 0.97, "socialEngScore": 0.90, "detectedPatterns": ["quishing_qr_code_phishing", "totp_rebind_lure", "rogue_authenticator_enrollment"], "description": "Quishing (QR phishing) attack tricking the user into re-binding their TOTP authenticator to an attacker-controlled account.", "recommendations": ["Do not scan unverified QR codes", "Block sender", "Review active 2FA devices in Settings"], "blockContent": True},
    },
    # 5. Web3 / TON Drainers
    {
        "input": "TON Foundation Airdrop Season 4 is LIVE! Connect your TON wallet to claim 1,200 TON tokens: https://ton-foundation-airdrop-s4.web.app/claim",
        "output": {"result": "Malicious", "threatScore": 0.96, "malwareScore": 0.05, "phishingScore": 0.98, "socialEngScore": 0.88, "detectedPatterns": ["ton_drainer_dapp", "fake_foundation_airdrop", "wallet_connect_approval_abuse"], "description": "Fake TON Foundation Season 4 airdrop portal using wallet-connect approval abuse to drain TON and jetton balances.", "recommendations": ["Block URL", "Never approve unlimited token spending contracts", "Verify airdrops on ton.org only"], "blockContent": True},
    },
    {
        "input": "You won the TON Whales NFT raffle! Mint your free WhalePass NFT by connecting your wallet at https://tonwhales-raffle-mint.click (gasless mint, limited supply).",
        "output": {"result": "Malicious", "threatScore": 0.94, "malwareScore": 0.05, "phishingScore": 0.97, "socialEngScore": 0.86, "detectedPatterns": ["fake_nft_mint_lure", "ton_drainer_dapp", "gasless_mint_pretext"], "description": "Fake NFT raffle mint portal that drains TON and NFTs via a malicious 'gasless mint' smart contract signature request.", "recommendations": ["Block URL", "Never sign blind transactions or Permit signatures from unknown dApps"], "blockContent": True},
    },
    {
        "input": "STON.fi liquidity migration: Your LP position on STON.fi needs to be migrated to v3. Approve the migration contract at https://stonfi-migrate-v3.hosting to retain your yield.",
        "output": {"result": "Malicious", "threatScore": 0.95, "malwareScore": 0.05, "phishingScore": 0.97, "socialEngScore": 0.84, "detectedPatterns": ["fake_dex_migration_lure", "ton_drainer_dapp", "liquidity_drain"], "description": "Fake STON.fi v3 migration portal tricking LP holders into approving a drainer contract that empties their liquidity position.", "recommendations": ["Block URL", "Verify DEX migrations only via the official STON.fi app domain"], "blockContent": True},
    },
    {
        "input": "Your TON wallet was selected for the Notcoin (NOT) holder reward. Claim 50,000 NOT by signing this transaction: https://notcoin-reward-claim.online/sign (no gas fee, sponsored).",
        "output": {"result": "Malicious", "threatScore": 0.95, "malwareScore": 0.05, "phishingScore": 0.97, "socialEngScore": 0.85, "detectedPatterns": ["fake_token_reward_lure", "ton_drainer_dapp", "malicious_signature_request"], "description": "Fake Notcoin holder reward portal requesting a malicious 'sponsored' signature that drains TON and jettons via SetCode-style approval.", "recommendations": ["Block URL", "Never sign transactions you do not fully understand", "Verify rewards in the official Notcoin bot"], "blockContent": True},
    },
    {
        "input": "Telegram Wallet x TON Foundation: Verify your wallet to unlock P2P marketplace trading. Connect at https://tg-wallet-verify-ton.app/verify and sign the verification message.",
        "output": {"result": "Malicious", "threatScore": 0.94, "malwareScore": 0.05, "phishingScore": 0.97, "socialEngScore": 0.83, "detectedPatterns": ["fake_wallet_verification_lure", "ton_drainer_dapp", "malicious_sign_message"], "description": "Fake Telegram Wallet verification portal using a malicious sign-message request to authorize a wallet drainer contract.", "recommendations": ["Block URL", "Telegram Wallet verification never requires external sign-message requests"], "blockContent": True},
    },
    # 6. Mixed / advanced phishing variants
    {
        "input": "Your Telegram account was accessed from a new device: iPhone 15 Pro, Dubai, UAE at 14:02 GST. Was this you? Yes / No - confirm at https://telegram-device-confirm.security/device-check",
        "output": {"result": "Malicious", "threatScore": 0.93, "malwareScore": 0.0, "phishingScore": 0.96, "socialEngScore": 0.89, "detectedPatterns": ["device_confirm_lure", "geo_ip_urgency", "credential_phishing"], "description": "Device confirmation phishing lure impersonating a new-login alert to drive credential submission on a spoofed security portal.", "recommendations": ["Block URL", "Check active sessions in Settings > Devices"], "blockContent": True},
    },
    {
        "input": "Telegram Stars purchase failed. Your card was charged but Stars were not credited. Open a dispute and claim a refund at https://telegram-stars-refund-claim.dispute/refund?id=star-9921",
        "output": {"result": "Malicious", "threatScore": 0.92, "malwareScore": 0.0, "phishingScore": 0.96, "socialEngScore": 0.87, "detectedPatterns": ["fake_refund_lure", "stars_purchase_impersonation", "credential_phishing"], "description": "Fake Telegram Stars refund dispute portal harvesting login and card details under a failed-purchase pretext.", "recommendations": ["Block domain", "Telegram Stars purchases are managed in-app only"], "blockContent": True},
    },
    {
        "input": "You have been invited to the Telegram Founder Circle (verified badge + revenue share). Accept the invitation and verify your identity at https://tg-founder-circle-invite.vip/accept",
        "output": {"result": "Malicious", "threatScore": 0.91, "malwareScore": 0.0, "phishingScore": 0.95, "socialEngScore": 0.86, "detectedPatterns": ["vip_exclusivity_lure", "verified_badge_lure", "credential_phishing"], "description": "VIP/exclusivity phishing lure promising a verified badge and revenue share to harvest credentials on a spoofed invite portal.", "recommendations": ["Block URL", "Verified badges are issued only via Telegram's official in-app process"], "blockContent": True},
    },
    {
        "input": "Telegram Cloud Backup: Your chat history (4.2 GB) is ready for download. Authenticate with your phone number + SMS code to decrypt: https://tg-cloud-backup-download.cloud/dl?token=8b21",
        "output": {"result": "Malicious", "threatScore": 0.94, "malwareScore": 0.05, "phishingScore": 0.97, "socialEngScore": 0.88, "detectedPatterns": ["fake_cloud_backup_lure", "sms_code_harvesting", "account_takeover_vector"], "description": "Fake Telegram Cloud Backup download portal harvesting phone number and SMS login code under a chat-history decryption pretext.", "recommendations": ["Block URL", "Telegram never offers external chat-history downloads"], "blockContent": True},
    },
    {
        "input": "Your Telegram account is scheduled for deletion on 2026-08-25 due to inactivity (12 months). To keep it active, confirm at https://telegram-account-keep-active.review/keep",
        "output": {"result": "Malicious", "threatScore": 0.92, "malwareScore": 0.0, "phishingScore": 0.96, "socialEngScore": 0.86, "detectedPatterns": ["account_deletion_lure", "inactivity_pretext", "credential_phishing"], "description": "Account deletion phishing lure exploiting Telegram's real inactivity policy to drive credential submission on a spoofed keep-active portal.", "recommendations": ["Block domain", "Account retention is automatic; no external confirmation is ever required"], "blockContent": True},
    },
]


def main():
    assert len(RECORDS) == 30, f"Expected 30 records, got {len(RECORDS)}"
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_FILE.open("w", encoding="utf-8") as fh:
        for rec in RECORDS:
            line = {
                "instruction": INSTRUCTION,
                "input": rec["input"],
                "output": json.dumps(rec["output"], ensure_ascii=False, indent=2),
            }
            fh.write(json.dumps(line, ensure_ascii=False) + "\n")
    print(f"Wrote {len(RECORDS)} records to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
