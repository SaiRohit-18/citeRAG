# Northwind Labs — IT and Information Security Policy (Policy SEC-301)

*Sample document for the CiteRAG demo. Northwind Labs is a fictional company.*

## Accounts and passwords

Passwords must be at least 14 characters long and must not be reused across systems. Use the company-provided 1Password vault to store all work credentials. Passwords do not expire on a schedule, but must be changed immediately if a compromise is suspected.

Multi-factor authentication (MFA) is mandatory for email, the VPN, GitHub, AWS and the HR portal. Hardware security keys (YubiKey) are required for anyone with production AWS access.

## Devices

Company laptops are encrypted with full-disk encryption and managed through Kandji (macOS) or Intune (Windows). Do not disable the endpoint protection agent. Screens must lock automatically after 5 minutes of inactivity.

Personal devices may access email and Slack only through the approved mobile apps with a device passcode enabled. Company source code must never be stored on personal devices.

## Data classification

Data is classified into four levels: Public, Internal, Confidential and Restricted. Customer personal data and production database exports are Restricted and may only be stored in approved encrypted systems. Restricted data must never be pasted into external AI tools or chatbots that are not on the approved-tools list.

## Reporting incidents

Report any suspected security incident — a phishing email you clicked, a lost laptop, or accidental data exposure — to security@northwindlabs.example within 1 hour of discovery, and post in the #security-incidents Slack channel. Lost or stolen devices must also be reported so they can be remotely wiped.

## Access reviews

Managers review their team's system access every quarter. Access for departing employees is revoked by IT on their last working day.
